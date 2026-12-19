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

"""Reusable Loop Transformer execution mixin, checkpoint upgrade hook, and telemetry."""

from __future__ import annotations

import typing as tp
from contextlib import contextmanager
from contextvars import ContextVar

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn, with_sharding_constraint

from easydel.infra.sharding import resolve_stage_mesh
from easydel.infra.utils import ArrayParam

logger = get_logger(__name__)

_BYPASS_LOOP_CORE: ContextVar[bool] = ContextVar("easydel_bypass_loop_core", default=False)
_CAPTURE_LOOP_AUX_STATES: ContextVar[bool | None] = ContextVar("easydel_capture_loop_aux_states", default=None)

_LOOP_RESIDUAL_PROJ_SUFFIXES: tuple[tuple[str, ...], ...] = (
    ("self_attn", "o_proj", "weight"),
    ("self_attn", "o_proj", "bias"),
    ("linear_attn", "out_proj", "weight"),
    ("linear_attn", "out_proj", "bias"),
    ("mlp", "down_proj", "weight"),
    ("mlp", "down_proj", "bias"),
    ("mlp", "experts", "down_proj", "weight"),
    ("mlp", "experts", "down_proj", "bias"),
    ("mlp", "shared_expert", "down_proj", "weight"),
    ("mlp", "shared_expert", "down_proj", "bias"),
)


def is_loop_core_bypassed() -> bool:
    """Return whether expanded loop-core execution is bypassed via :func:`bypass_loop_core`."""
    return bool(_BYPASS_LOOP_CORE.get())


@contextmanager
def bypass_loop_core(enabled: bool = True) -> tp.Iterator[None]:
    """Temporarily bypass the expanded PGLE loop core so forward runs ``Prelude -> Coda`` only."""
    token = _BYPASS_LOOP_CORE.set(bool(enabled))
    try:
        yield
    finally:
        _BYPASS_LOOP_CORE.reset(token)


def get_capture_loop_aux_states() -> bool | None:
    """Return the active :func:`capture_loop_aux_states` override (``None`` defers to config)."""
    return _CAPTURE_LOOP_AUX_STATES.get()


@contextmanager
def capture_loop_aux_states(enabled: bool | None = True) -> tp.Iterator[None]:
    """Override whether looped backbones compute intermediate-pass coda hidden states."""
    token = _CAPTURE_LOOP_AUX_STATES.set(None if enabled is None else bool(enabled))
    try:
        yield
    finally:
        _CAPTURE_LOOP_AUX_STATES.reset(token)


def _zero_init_core_residual_projections(core_layers: nn.ModuleList) -> None:
    """Zero-initialize residual output projections on ``loop_core_layers`` for Step-0 identity."""
    for layer in core_layers:
        for attr_chain in (
            ("self_attn", "o_proj"),
            ("linear_attn", "out_proj"),
            ("mlp", "down_proj"),
            ("mlp", "experts", "down_proj"),
            ("mlp", "shared_expert", "down_proj"),
        ):
            mod: tp.Any = layer
            for attr in attr_chain:
                if (mod := getattr(mod, attr, None)) is None:
                    break
            if mod is None:
                continue
            for param_name in ("weight", "bias"):
                param = getattr(mod, param_name, None)
                val = getattr(param, "value", None)
                if val is not None and not isinstance(val, jax.ShapeDtypeStruct):
                    param.value = jnp.zeros_like(val)


def materialize_missing_loop_state(
    config: tp.Any,
    state: dict[tuple[tp.Any, ...], tp.Any],
    expected_leaves: dict[tuple[tp.Any, ...], tp.Any],
) -> dict[tuple[tp.Any, ...], tp.Any]:
    """Initialize missing Loop Transformer leaves when loading a non-looped checkpoint."""
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if not getattr(text_config, "is_looped", False):
        return state

    is_expanded = str(getattr(text_config, "loop_mode", "shared") or "shared") == "expanded"
    zero_init_residual = bool(getattr(text_config, "loop_zero_init_residual_proj", True))
    src_start = int(text_config.resolved_loop_source_start_layer) if is_expanded else 0
    init_biases = text_config.resolved_loop_gate_init_biases
    reentry_init_bias = float(getattr(text_config, "loop_reentry_init_bias", 0.0))
    str_key_to_val: dict[tuple[str, ...], tp.Any] = {tuple(str(p) for p in k): v for k, v in state.items()}

    added = 0
    for key, leaf in expected_leaves.items():
        str_parts = tuple(str(p) for p in key)
        if key in state or str_parts in str_key_to_val or not hasattr(leaf, "shape"):
            continue
        if is_expanded and "loop_core_layers" in str_parts:
            core_pos = str_parts.index("loop_core_layers")
            if core_pos + 1 >= len(str_parts):
                continue
            core_idx = int(str_parts[core_pos + 1])
            rest = str_parts[core_pos + 2 :]
            src_layer_idx = src_start + core_idx
            src_val = str_key_to_val.get((*str_parts[:core_pos], "layers", str(src_layer_idx), *rest))
            if src_val is None or (hasattr(src_val, "shape") and tuple(src_val.shape) != tuple(leaf.shape)):
                base_num_layers = int(getattr(text_config, "num_hidden_layers", 0) or 0)
                has_plt = hasattr(text_config, "physical_layer_type")
                target_ltype = text_config.physical_layer_type(base_num_layers + core_idx) if has_plt else None
                candidates = sorted(range(base_num_layers), key=lambda idx: abs(idx - src_layer_idx))
                fallback_val = None
                for pass_match_type in (True, False):
                    for cand_idx in candidates:
                        if (
                            pass_match_type
                            and target_ltype is not None
                            and has_plt
                            and text_config.physical_layer_type(cand_idx) != target_ltype
                        ):
                            continue
                        cand_val = str_key_to_val.get((*str_parts[:core_pos], "layers", str(cand_idx), *rest))
                        if cand_val is not None and (
                            not hasattr(cand_val, "shape") or tuple(cand_val.shape) == tuple(leaf.shape)
                        ):
                            fallback_val = cand_val
                            break
                    if fallback_val is not None:
                        break
                if fallback_val is not None:
                    src_val = fallback_val
            is_residual_proj = zero_init_residual and any(
                len(rest) >= len(suf) and rest[-len(suf) :] == suf for suf in _LOOP_RESIDUAL_PROJ_SUFFIXES
            )
            if is_residual_proj:
                if isinstance(src_val, jax.Array) and tuple(src_val.shape) == tuple(leaf.shape):
                    state[key] = jnp.zeros_like(src_val)
                else:
                    state[key] = np.zeros(
                        leaf.shape, dtype=np.dtype(getattr(src_val, "dtype", getattr(leaf, "dtype", np.float32)))
                    )
                added += 1
            elif src_val is not None:
                state[key] = jnp.copy(src_val) if isinstance(src_val, jax.Array) else np.array(src_val, copy=True)
                added += 1
        elif "loop_gates" in str_parts:
            gate_pos = str_parts.index("loop_gates")
            if gate_pos + 1 >= len(str_parts):
                continue
            gate_idx = int(str_parts[gate_pos + 1])
            state[key] = (
                np.full(leaf.shape, float(init_biases[gate_idx]), dtype=np.float32)
                if len(str_parts) >= 2 and str_parts[-2:] == ("proj", "bias")
                else np.zeros(leaf.shape, dtype=np.float32)
            )
            added += 1
        elif "loop_reentry_gates" in str_parts:
            state[key] = (
                np.full(leaf.shape, reentry_init_bias, dtype=np.float32)
                if len(str_parts) >= 2 and str_parts[-2:] == ("proj", "bias")
                else np.zeros(leaf.shape, dtype=np.float32)
            )
            added += 1
        elif "loop_iter_embeddings" in str_parts:
            state[key] = np.zeros(leaf.shape, dtype=np.float32)
            added += 1

    if added:
        if is_expanded:
            logger.info(
                "Initialized %d missing PGLE expanded loop leaf/leaves (insert=%d, core=%d from src=%d, K=%d, "
                "zero_init_residual_proj=%s, init_biases=%s).",
                added,
                int(text_config.loop_insert_layer),
                int(text_config.loop_core_num_layers),
                src_start,
                int(text_config.num_loop_iterations),
                zero_init_residual,
                init_biases,
            )
        else:
            logger.info(
                "Initialized %d missing Loop Transformer leaf/leaves for layers [%d, %d) x %d (init_biases=%s).",
                added,
                int(text_config.loop_start_layer),
                int(text_config.loop_end_layer),
                int(text_config.num_loop_iterations),
                init_biases,
            )
    return state


def _resolve_loop_geometry(
    cfg: tp.Any,
    layers: tp.Sequence[tp.Any],
    core_layers_attr: tp.Any,
    *,
    missing_core_exc: Exception,
) -> tuple[bool, int, int, nn.ModuleList, tuple[int, ...]]:
    is_expanded = str(getattr(cfg, "loop_mode", "shared") or "shared") == "expanded"
    if is_expanded:
        if core_layers_attr is None:
            raise missing_core_exc
        prelude_end = int(cfg.loop_insert_layer)
        return (
            True,
            prelude_end,
            prelude_end,
            core_layers_attr,
            tuple(len(layers) + c for c in range(len(core_layers_attr))),
        )
    prelude_end = int(cfg.loop_start_layer)
    coda_start = int(cfg.loop_end_layer)
    return (
        False,
        prelude_end,
        coda_start,
        nn.ModuleList(list(layers[prelude_end:coda_start])),
        tuple(range(prelude_end, coda_start)),
    )


def _shard_loop_hidden(hidden_states: Array, cfg: tp.Any) -> Array:
    return apply_logical_sharding(
        hidden_states,
        dynamic_axes=common_types.HiddenStateSharding,
        partition_manager=cfg.runtime_sharding_resolver,
    )


class LoopTransformerMixin:
    """Mixin adding shared or PGLE-expanded Loop Transformer execution to :class:`EasyDeLBaseModule`."""

    def _init_loop_modules(
        self,
        *,
        rngs: spx.Rngs,
        norm_cls: type[spx.Module] | None = None,
        layer_builder: tp.Callable[[int], spx.Module] | None = None,
    ) -> None:
        """Initialize ``loop_gates``, ``loop_reentry_gates``, ``loop_iter_embeddings``, and ``loop_core_layers``."""
        self.config.validate_loop_config()
        if not self.config.is_looped:
            self.loop_gates = self.loop_reentry_gates = self.loop_iter_embeddings = self.loop_core_layers = None
            return

        from easydel.layers.loop import LoopGate

        def _make_gates(biases: tp.Sequence[float], pass_offset: int = 0) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    LoopGate(
                        config=self.config,
                        init_bias=bias,
                        dtype=self.dtype,
                        param_dtype=self.param_dtype,
                        precision=self.precision,
                        pass_index=pass_offset + it,
                        norm_cls=norm_cls,
                        rngs=rngs,
                    )
                    for it, bias in enumerate(biases)
                ]
            )

        num_loops = int(self.config.num_loop_iterations)
        self.loop_gates = _make_gates(self.config.resolved_loop_gate_init_biases[:num_loops])
        reentry_mode = str(getattr(self.config, "loop_reentry_mode", "none") or "none")
        if reentry_mode == "gated" and num_loops > 1:
            reentry_bias = float(getattr(self.config, "loop_reentry_init_bias", 0.0))
            self.loop_reentry_gates = _make_gates([reentry_bias] * (num_loops - 1), pass_offset=100)
        else:
            self.loop_reentry_gates = None

        self.loop_iter_embeddings = (
            ArrayParam.bound(
                shape=(num_loops, self.config.hidden_size),
                dtype=self.param_dtype,
                init_method="zeros",
                key=rngs.param,
            )
            if self.config.loop_use_iteration_embedding
            else None
        )
        if str(getattr(self.config, "loop_mode", "shared") or "shared") == "expanded":
            if layer_builder is None:
                raise ValueError(
                    f"{type(self).__name__} has loop_mode='expanded' but did not pass `layer_builder` "
                    "to _init_loop_modules()."
                )
            base_n, core_n = int(self.config.num_hidden_layers), int(self.config.loop_core_num_layers)
            self.loop_core_layers = nn.ModuleList([layer_builder(base_n + c) for c in range(core_n)])
            if bool(getattr(self.config, "loop_zero_init_residual_proj", True)):
                _zero_init_core_residual_projections(self.loop_core_layers)
        else:
            self.loop_core_layers = None

    def _upgrade_legacy_native_state(
        self,
        state: dict[tuple[tp.Any, ...], tp.Any],
        expected_leaves: dict[tuple[tp.Any, ...], tp.Any],
    ) -> dict[tuple[tp.Any, ...], tp.Any]:
        """Auto-initialize missing loop leaves when loading a non-looped checkpoint."""
        return materialize_missing_loop_state(self.config, state, expected_leaves)

    def _block_is_full_attention(self, block: tp.Any, *, all_core_full: bool) -> bool:
        if all_core_full:
            return True
        if (explicit := getattr(block, "is_full_attention", None)) is not None:
            return bool(explicit)
        self_attn = getattr(block, "self_attn", None)
        return (
            self_attn.sliding_window is None
            if (self_attn is not None and hasattr(self_attn, "sliding_window"))
            else True
        )

    def _run_looped_layers(
        self,
        *,
        layers: nn.ModuleList,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        step_fn: tp.Callable[..., tp.Any],
        mask_info: tp.Any = None,
        cache_views: tp.Any = None,
        past_key_values: tp.Any = None,
        trace_layers: bool = False,
        can_scan: bool = False,
        scan_scope: str = "text",
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        return_loop_aux_states: bool = False,
    ) -> tuple[tp.Any, ...]:
        """Execute Prelude + ``K``-pass gated Loop Core + Coda over ``layers``."""
        if self._pipeline_stage_count() > 1:
            raise ValueError(
                "Looped transformer execution requires pp=1 (pipeline_stage_count == 1) because "
                "re-entering the shared loop core creates a cycle across pipeline stages."
            )
        if getattr(self, "loop_gates", None) is None:
            raise RuntimeError(
                f"{type(self).__name__} has config.is_looped=True but loop_gates were not initialized; "
                "call self._init_loop_modules(rngs=rngs) in __init__."
            )

        cfg = self.config
        num_loops = int(cfg.num_loop_iterations)
        use_hybrid_kv = getattr(cfg, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window"
        iter_embeddings = getattr(self, "loop_iter_embeddings", None)
        reentry_gates = getattr(self, "loop_reentry_gates", None)
        capture_aux_override = _CAPTURE_LOOP_AUX_STATES.get()
        want_loop_aux = bool(
            return_loop_aux_states
            and num_loops > 1
            and (
                capture_aux_override
                if capture_aux_override is not None
                else float(getattr(cfg, "loop_aux_step_loss_weight", 0.0) or 0.0) > 0.0
            )
        )

        is_expanded, prelude_end, coda_start, core_list, core_phys_indices = _resolve_loop_geometry(
            cfg,
            layers,
            getattr(self, "loop_core_layers", None),
            missing_core_exc=RuntimeError(
                f"{type(self).__name__} has loop_mode='expanded' but loop_core_layers were not initialized; "
                "pass layer_builder=... to self._init_loop_modules() in __init__."
            ),
        )
        bypass_core = (
            (bool(getattr(cfg, "loop_bypass_core", False)) or is_loop_core_bypassed()) if is_expanded else False
        )
        # Unconditional: stop_gradient is zero-cost in eval and must stay active even when disable_dropout sets eval mode.
        stop_grad_prelude = bool(getattr(cfg, "loop_stop_gradient_prelude", False)) if is_expanded else False

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        use_scan = (
            bool(can_scan)
            and bool(cfg.scan_layers)
            and not output_hidden_states
            and not output_attentions
            and not output_router_logits
        )

        if use_scan:
            scan_kwargs = self._layer_scan_kwargs(scan_scope)

            def _plain_scan_step(block, h):
                return step_fn(block, h, None, None, False).hidden_states

            if prelude_end > 0:
                hidden_states = nn.ModuleList(list(layers[:prelude_end])).scan(
                    _plain_scan_step, hidden_states, trace=False, **scan_kwargs
                )
            if stop_grad_prelude:
                hidden_states = jax.lax.stop_gradient(hidden_states)
            x0_prelude = hidden_states

            aux_pass_inputs: list[Array] = []
            if not bypass_core:
                n_core_full = sum(1 for phys_idx in core_phys_indices if cfg.is_full_attention_layer(phys_idx))
                all_core_full = n_core_full == len(core_list)
                pass1_k_buf = pass1_v_buf = None
                if use_hybrid_kv and n_core_full > 0:
                    num_kv_heads = int(getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads)
                    head_dim = int(
                        getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // int(cfg.num_attention_heads))
                    )
                    kv_shape = (hidden_states.shape[0], hidden_states.shape[1], num_kv_heads, head_dim)
                    kv_spec = cfg.runtime_sharding_resolver.resolve(
                        dynamic_axes=common_types.AttnKVSharding, shape=kv_shape
                    )
                    buf_spec = PartitionSpec(None, *tuple(kv_spec))
                    stage_mesh = resolve_stage_mesh(cfg.mesh, arr=hidden_states) or cfg.mesh
                    pass1_k_buf = jnp.zeros((n_core_full, *kv_shape), dtype=hidden_states.dtype)
                    pass1_v_buf = jnp.zeros((n_core_full, *kv_shape), dtype=hidden_states.dtype)
                    if stage_mesh is not None:
                        pass1_k_buf = with_sharding_constraint(pass1_k_buf, buf_spec, mesh=stage_mesh)
                        pass1_v_buf = with_sharding_constraint(pass1_v_buf, buf_spec, mesh=stage_mesh)

                for loop_it in range(num_loops):
                    x_prev = hidden_states
                    if loop_it > 0 and reentry_gates is not None:
                        hidden_states = _shard_loop_hidden(reentry_gates[loop_it - 1](x0_prelude, x_prev), cfg)
                    if iter_embeddings is not None:
                        hidden_states = hidden_states + iter_embeddings.value[loop_it].astype(hidden_states.dtype)
                    if use_hybrid_kv and n_core_full > 0 and loop_it == 0:
                        assert pass1_k_buf is not None and pass1_v_buf is not None

                        def _pass1_scan_step(block, carry):
                            h_in, k_arr, v_arr, f_idx = carry
                            if self._block_is_full_attention(block, all_core_full=all_core_full):
                                layer_out, captured = step_fn(block, h_in, None, None, True)
                                k_g, v_g, _, _ = captured
                                k_arr = jax.lax.dynamic_update_index_in_dim(
                                    k_arr, k_g.astype(k_arr.dtype), f_idx, axis=0
                                )
                                v_arr = jax.lax.dynamic_update_index_in_dim(
                                    v_arr, v_g.astype(v_arr.dtype), f_idx, axis=0
                                )
                                return layer_out.hidden_states, k_arr, v_arr, f_idx + jnp.asarray(1, dtype=jnp.int32)
                            return step_fn(block, h_in, None, None, False).hidden_states, k_arr, v_arr, f_idx

                        hidden_states, pass1_k_buf, pass1_v_buf, _ = core_list.scan(
                            _pass1_scan_step,
                            (hidden_states, pass1_k_buf, pass1_v_buf, jnp.asarray(0, dtype=jnp.int32)),
                            trace=False,
                            **scan_kwargs,
                        )
                    elif use_hybrid_kv and n_core_full > 0 and loop_it > 0:
                        assert pass1_k_buf is not None and pass1_v_buf is not None

                        def _pass2_scan_step(block, carry, *, _k_ref=pass1_k_buf, _v_ref=pass1_v_buf):
                            h_in, f_idx = carry
                            if self._block_is_full_attention(block, all_core_full=all_core_full):
                                k_g = jax.lax.dynamic_index_in_dim(_k_ref, f_idx, axis=0, keepdims=False)
                                v_g = jax.lax.dynamic_index_in_dim(_v_ref, f_idx, axis=0, keepdims=False)
                                return (
                                    step_fn(block, h_in, None, (k_g, v_g, mask_info, None), False).hidden_states,
                                    f_idx + jnp.asarray(1, dtype=jnp.int32),
                                )
                            return step_fn(block, h_in, None, None, False).hidden_states, f_idx

                        hidden_states, _ = core_list.scan(
                            _pass2_scan_step,
                            (hidden_states, jnp.asarray(0, dtype=jnp.int32)),
                            trace=False,
                            **scan_kwargs,
                        )
                    else:
                        hidden_states = core_list.scan(_plain_scan_step, hidden_states, trace=False, **scan_kwargs)

                    hidden_states = _shard_loop_hidden(self.loop_gates[loop_it](x_prev, hidden_states), cfg)
                    if want_loop_aux and loop_it < num_loops - 1:
                        aux_pass_inputs.append(hidden_states)

            coda_list = nn.ModuleList(list(layers[coda_start:])) if coda_start < len(layers) else None
            if coda_list is not None:
                hidden_states = coda_list.scan(_plain_scan_step, hidden_states, trace=False, **scan_kwargs)
            loop_aux_states = (
                tuple(
                    coda_list.scan(_plain_scan_step, aux_h, trace=False, **scan_kwargs)
                    if coda_list is not None
                    else aux_h
                    for aux_h in aux_pass_inputs
                )
                if aux_pass_inputs
                else None
            )
            if return_loop_aux_states:
                return hidden_states, all_hidden_states, all_attentions, all_router_logits, loop_aux_states
            return hidden_states, all_hidden_states, all_attentions, all_router_logits

        pass1_kv_streams: dict[int, tuple] = {}
        cv, cache_slot = cache_views, 0

        def _run_block(block, slot, h, cv_in, *, shared_global_kv=None, return_shared_kv=False):
            nonlocal all_hidden_states, all_attentions, all_router_logits
            if output_hidden_states:
                all_hidden_states += (h,)
            layer_res = step_fn(
                block,
                h,
                self._layer_cache_view_at(cv_in, slot, enabled=trace_layers, cache=past_key_values),
                shared_global_kv,
                return_shared_kv,
            )
            layer_outputs, captured_kv = layer_res if return_shared_kv else (layer_res, None)
            if output_attentions:
                all_attentions += (layer_outputs.attention_weight,)
            cv_out = self._layer_cache_view_update(
                cv_in, slot, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
            )
            if output_router_logits and getattr(layer_outputs, "router_logits", None) is not None:
                all_router_logits += (layer_outputs.router_logits,)
            return layer_outputs.hidden_states, cv_out, captured_kv

        for phys_idx in range(0, prelude_end):
            hidden_states, cv, _ = _run_block(layers[phys_idx], cache_slot, hidden_states, cv)
            cache_slot += 1

        if stop_grad_prelude:
            hidden_states = jax.lax.stop_gradient(hidden_states)
        x0_prelude = hidden_states

        # Never inject stochastic-rounding dither into KV-cached autoregressive inference/rollouts.
        has_active_cache = cv is not None and any(v is not None for v in cv)
        aux_pass_inputs_ns: list[Array] = []
        if bypass_core:
            cache_slot += num_loops * len(core_list)
        else:
            gate_det = True if has_active_cache else None
            for loop_it in range(num_loops):
                x_prev = hidden_states
                if loop_it > 0 and reentry_gates is not None:
                    hidden_states = _shard_loop_hidden(
                        reentry_gates[loop_it - 1](x0_prelude, x_prev, deterministic=gate_det), cfg
                    )
                if iter_embeddings is not None:
                    hidden_states = hidden_states + iter_embeddings.value[loop_it].astype(hidden_states.dtype)
                for core_block, phys_idx in zip(core_list, core_phys_indices, strict=True):
                    is_full_attn = cfg.is_full_attention_layer(phys_idx)
                    capture_kv = use_hybrid_kv and is_full_attn and loop_it == 0
                    shared_kv = (
                        pass1_kv_streams.get(phys_idx) if (use_hybrid_kv and is_full_attn and loop_it > 0) else None
                    )
                    hidden_states, cv, captured_kv = _run_block(
                        core_block,
                        cache_slot,
                        hidden_states,
                        cv,
                        shared_global_kv=shared_kv,
                        return_shared_kv=capture_kv,
                    )
                    if capture_kv and captured_kv is not None:
                        pass1_kv_streams[phys_idx] = captured_kv
                    cache_slot += 1
                hidden_states = _shard_loop_hidden(
                    self.loop_gates[loop_it](x_prev, hidden_states, deterministic=gate_det), cfg
                )
                if want_loop_aux and not has_active_cache and loop_it < num_loops - 1:
                    aux_pass_inputs_ns.append(hidden_states)

        for phys_idx in range(coda_start, len(layers)):
            hidden_states, cv, _ = _run_block(layers[phys_idx], cache_slot, hidden_states, cv)
            cache_slot += 1

        loop_aux_states_ns: tuple[Array, ...] | None = None
        if aux_pass_inputs_ns:
            aux_coda_outs_ns = []
            for aux_h in aux_pass_inputs_ns:
                for phys_idx in range(coda_start, len(layers)):
                    aux_h = step_fn(layers[phys_idx], aux_h, None, None, False).hidden_states
                aux_coda_outs_ns.append(aux_h)
            loop_aux_states_ns = tuple(aux_coda_outs_ns)

        if return_loop_aux_states:
            return hidden_states, all_hidden_states, all_attentions, all_router_logits, loop_aux_states_ns
        return hidden_states, all_hidden_states, all_attentions, all_router_logits


def _resolve_loop_layers(text_model: tp.Any):
    for attr in ("layers", "h", "blocks"):
        if (seq := getattr(text_model, attr, None)) is not None:
            return seq
    raise AttributeError(f"{type(text_model).__name__} has no 'layers', 'h', or 'blocks' container.")


def _resolve_loop_embed(text_model: tp.Any, input_ids: Array) -> Array:
    for attr in ("embed_tokens", "wte", "word_embeddings", "embed_in", "tok_embeddings"):
        if (emb := getattr(text_model, attr, None)) is not None:
            return emb(input_ids.astype("i4"))
    if hasattr(text_model, "get_embedding"):
        return text_model.get_embedding()(input_ids.astype("i4"))
    raise AttributeError(f"Unable to locate token embedding layer on {type(text_model).__name__}.")


def _resolve_loop_final_norm(text_model: tp.Any, hidden_states: Array) -> Array:
    for attr in ("norm", "ln_f", "norm_f", "final_layer_norm", "final_layernorm"):
        if (norm := getattr(text_model, attr, None)) is not None:
            return norm(hidden_states)
    return hidden_states


def _unwrap_loop_text_model(model: tp.Any) -> tp.Any:
    tm = model
    for _ in range(4):
        if getattr(tm, "loop_gates", None) is not None:
            return tm
        advanced = False
        for attr in ("model", "transformer", "gpt_neox", "language_model", "decoder"):
            sub = getattr(tm, attr, None)
            if sub is not None and sub is not tm and hasattr(sub, "config"):
                tm, advanced = sub, True
                break
        if not advanced:
            break
    return tm


def compute_loop_gate_stats(
    model: tp.Any,
    input_ids: Int[Array, "batch seq_len"],
    attention_mask: Bool[Array, "batch seq_len"] | None = None,
    *,
    assistant_mask: Bool[Array, "batch seq_len"] | None = None,
    include_knockout: bool = False,
) -> dict[str, tp.Any]:
    """Run a diagnostic forward pass collecting Loop Transformer gate statistics and optional knockout ablations."""
    text_model = _unwrap_loop_text_model(model)
    cfg = text_model.config
    if not getattr(cfg, "is_looped", False) or getattr(text_model, "loop_gates", None) is None:
        raise ValueError("compute_loop_gate_stats requires a looped EasyDeL model with initialized loop_gates.")

    @spx.jit
    def _run_telemetry(m, ids, attn_mask, asst_mask):
        lm_head = getattr(m, "lm_head", None)
        tm = _unwrap_loop_text_model(m)
        tcfg = tm.config
        mask_info = MaskInfo.dynamic_init(mask_info=None, input_ids=ids, attention_mask=attn_mask)
        position_ids = mask_info.q_position_ids
        hidden_states = _resolve_loop_embed(tm, ids)
        tm_layers = _resolve_loop_layers(tm)
        frequencies = (
            tm.frequencies
            if hasattr(tm, "frequencies")
            else (tcfg.get_basic_frequencies() if hasattr(tcfg, "get_basic_frequencies") else None)
        )
        mode = common_types.MODE_TRAIN

        is_expanded, prelude_end, coda_start, core_blocks, core_phys_indices = _resolve_loop_geometry(
            tcfg,
            tm_layers,
            getattr(tm, "loop_core_layers", None),
            missing_core_exc=ValueError(
                "compute_loop_gate_stats requires initialized loop_core_layers in expanded mode."
            ),
        )
        num_loops = int(tcfg.num_loop_iterations)
        use_hybrid_kv = getattr(tcfg, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window"
        pass1_kv_streams: dict[int, tuple] = {}

        def _call_block(block: tp.Any, h_in: Array, *, shared_kv=None, capture_kv: bool = False):
            layer_kwargs: dict[str, tp.Any] = {
                "hidden_states": h_in,
                "mask_info": mask_info,
                "position_ids": position_ids,
                "mode": mode,
                "frequencies": frequencies,
            }
            if shared_kv is not None:
                layer_kwargs["shared_global_kv"] = shared_kv
            if capture_kv:
                layer_kwargs["return_shared_kv"] = True
            return block(**layer_kwargs)

        def _run_coda(h_in):
            h = h_in
            for phys_idx in range(coda_start, len(tm_layers)):
                h = _call_block(tm_layers[phys_idx], h).hidden_states
            return _resolve_loop_final_norm(tm, h)

        def _score_hidden_nll(h_normed):
            proj = m.compute_lm_logits if hasattr(m, "compute_lm_logits") else lm_head
            logits = proj(h_normed[:, :-1, :]).astype(jnp.float32)
            targets = ids[:, 1:].astype(jnp.int32)
            return -jnp.take_along_axis(jax.nn.log_softmax(logits, axis=-1), targets[..., None], axis=-1)[..., 0]

        def _run_loop_core(h_in, *, loop_it: int, capture_pass1_kv: bool, use_shared_kv: bool):
            h_cur = h_in
            if (iter_emb := getattr(tm, "loop_iter_embeddings", None)) is not None:
                h_cur = h_cur + iter_emb.value[loop_it].astype(h_cur.dtype)
            for core_block, phys_idx in zip(core_blocks, core_phys_indices, strict=True):
                is_full_attn = tcfg.is_full_attention_layer(phys_idx)
                capture_kv = capture_pass1_kv and is_full_attn
                shared_kv = pass1_kv_streams.get(phys_idx) if (use_shared_kv and is_full_attn) else None
                layer_res = _call_block(core_block, h_cur, shared_kv=shared_kv, capture_kv=capture_kv)
                if capture_kv:
                    layer_out, captured_kv = layer_res
                    if captured_kv is not None:
                        pass1_kv_streams[phys_idx] = captured_kv
                else:
                    layer_out = layer_res
                h_cur = layer_out.hidden_states
            return h_cur

        for phys_idx in range(0, prelude_end):
            hidden_states = _call_block(tm_layers[phys_idx], hidden_states).hidden_states
        x0_prelude = hidden_states

        per_pass_arrays: list[tuple[Array, ...]] = []
        per_pass_token_betas: list[Array] = []
        valid_mask = (
            jnp.asarray(attn_mask, dtype=jnp.bool_) if attn_mask is not None else jnp.ones(ids.shape, dtype=jnp.bool_)
        )
        vm = valid_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(vm), 1.0)
        eps = 1e-8
        reentry_gates = getattr(tm, "loop_reentry_gates", None)

        for loop_it in range(num_loops):
            x_prev = hidden_states
            h_core_in = (
                reentry_gates[loop_it - 1](x0_prelude, x_prev, deterministic=True)
                if (loop_it > 0 and reentry_gates is not None)
                else x_prev
            )
            h_cand = _run_loop_core(
                h_core_in,
                loop_it=loop_it,
                capture_pass1_kv=use_hybrid_kv and loop_it == 0,
                use_shared_kv=use_hybrid_kv and loop_it > 0,
            )
            beta = tm.loop_gates[loop_it].compute_beta(x_prev, h_cand)
            delta_f32 = h_cand.astype(jnp.float32) - x_prev.astype(jnp.float32)
            x_prev_f32 = x_prev.astype(jnp.float32)
            x_out_f32 = x_prev_f32 + beta * delta_f32
            hidden_states = x_out_f32.astype(x_prev.dtype)

            token_beta = jnp.mean(beta, axis=-1)
            per_pass_token_betas.append(token_beta)
            b_mean = jnp.sum(token_beta * vm) / denom
            b_std = jnp.sqrt(jnp.maximum(jnp.sum(((token_beta - b_mean) ** 2) * vm) / denom, 0.0))
            b_min = jnp.min(jnp.where(valid_mask, token_beta, jnp.inf))
            b_max = jnp.max(jnp.where(valid_mask, token_beta, -jnp.inf))

            rms_prev = jnp.sqrt(jnp.mean(x_prev_f32**2, axis=-1) + eps)
            rms_out = jnp.sqrt(jnp.mean(x_out_f32**2, axis=-1) + eps)
            rms_delta = jnp.sqrt(jnp.mean(delta_f32**2, axis=-1) + eps)
            per_pass_arrays.append(
                (
                    b_mean,
                    b_std,
                    b_min,
                    b_max,
                    jnp.sum((rms_out / rms_prev) * vm) / denom,
                    jnp.sum((rms_delta / rms_prev) * vm) / denom,
                )
            )

        hidden_states = _run_coda(hidden_states)
        can_score_logits = hasattr(m, "compute_lm_logits") or lm_head is not None
        if can_score_logits and ids.shape[1] >= 2 and per_pass_token_betas:
            nll = _score_hidden_nll(hidden_states)
            pair_valid = valid_mask[:, :-1] & valid_mask[:, 1:]
            pv = pair_valid.astype(jnp.float32)
            p_denom = jnp.maximum(jnp.sum(pv), 1.0)
            mean_nll_val = jnp.sum(nll * pv) / p_denom

            av = (
                (jnp.asarray(asst_mask, dtype=jnp.bool_)[:, 1:] & pair_valid).astype(jnp.float32)
                if asst_mask is not None
                else pv
            )
            a_denom = jnp.maximum(jnp.sum(av), 1.0)
            full_asst_nll = jnp.sum(nll * av) / a_denom

            nll_c = (nll - mean_nll_val) * pv
            nll_ss = jnp.sum(nll_c**2)
            per_pass_corrs: list[Array] = []
            for tb in per_pass_token_betas:
                b_i = tb[:, :-1]
                b_c = (b_i - jnp.sum(b_i * pv) / p_denom) * pv
                std_prod = jnp.sqrt(jnp.sum(b_c**2) * nll_ss)
                per_pass_corrs.append(
                    jnp.where(std_prod > 1e-12, jnp.sum(b_c * nll_c) / jnp.maximum(std_prod, 1e-12), 0.0)
                )

            knockout_arrays = None
            if include_knockout:
                final_it = num_loops - 1
                h_cand_gz = _run_loop_core(
                    x0_prelude, loop_it=final_it, capture_pass1_kv=False, use_shared_kv=use_hybrid_kv
                )
                nll_gz = _score_hidden_nll(_run_coda(tm.loop_gates[final_it](x0_prelude, h_cand_gz)))
                h_sp = x0_prelude
                if not is_expanded:
                    for phys_idx in range(prelude_end, coda_start):
                        h_sp = _call_block(tm_layers[phys_idx], h_sp).hidden_states
                nll_sp = _score_hidden_nll(_run_coda(h_sp))
                knockout_arrays = (
                    full_asst_nll,
                    jnp.sum(nll_gz * pv) / p_denom,
                    jnp.sum(nll_gz * av) / a_denom,
                    jnp.sum(nll_sp * pv) / p_denom,
                    jnp.sum(nll_sp * av) / a_denom,
                )
            return per_pass_arrays, mean_nll_val, per_pass_corrs[0], per_pass_corrs, knockout_arrays
        return per_pass_arrays, None, None, None, None

    per_pass_arrays, mean_nll_arr, corr_arr, per_pass_corr_arrs, knockout_arrs = _run_telemetry(
        model, input_ids, attention_mask, assistant_mask
    )
    per_pass = [
        {
            "pass_index": idx + 1,
            "gate_mean": float(vals[0]),
            "gate_std": float(vals[1]),
            "gate_min": float(vals[2]),
            "gate_max": float(vals[3]),
            "norm_ratio": float(vals[4]),
            "delta_ratio": float(vals[5]),
            "loss_corr": float(per_pass_corr_arrs[idx]) if per_pass_corr_arrs is not None else None,
        }
        for idx, vals in enumerate(per_pass_arrays)
    ]
    out: dict[str, tp.Any] = {
        "per_pass": per_pass,
        "pass1_loss_corr": float(corr_arr) if corr_arr is not None else None,
        "mean_nll": float(mean_nll_arr) if mean_nll_arr is not None else None,
    }
    if include_knockout and knockout_arrs is not None and mean_nll_arr is not None:
        full_all = float(mean_nll_arr)
        full_asst, gz_all, gz_asst, sp_all, sp_asst = (float(x) for x in knockout_arrs)
        has_asst = assistant_mask is not None
        out["knockout"] = {
            "full_all_nll": full_all,
            "full_asst_nll": full_asst if has_asst else None,
            "gate_zero": {
                "all_nll": gz_all,
                "all_delta_nll": gz_all - full_all,
                "asst_nll": gz_asst if has_asst else None,
                "asst_delta_nll": (gz_asst - full_asst) if has_asst else None,
            },
            "single_pass": {
                "all_nll": sp_all,
                "all_delta_nll": sp_all - full_all,
                "asst_nll": sp_asst if has_asst else None,
                "asst_delta_nll": (sp_asst - full_asst) if has_asst else None,
            },
        }
    return out


__all__ = (
    "LoopTransformerMixin",
    "bypass_loop_core",
    "capture_loop_aux_states",
    "compute_loop_gate_stats",
    "get_capture_loop_aux_states",
    "is_loop_core_bypassed",
    "materialize_missing_loop_state",
)
