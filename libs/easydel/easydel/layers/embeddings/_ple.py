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

"""Per-Layer Embedding (PLE) hashed n-gram injection layer (Qwen4 family)."""

from __future__ import annotations

import math
import typing as tp
from functools import partial

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int
from spectrax.common_types import Replicated

from easydel.infra.sharding import sharding_for_layout

from ..linears import ColumnParallelLinear
from ..norms import RMSNorm
from ._ngram import NGramEmbed

__all__ = ("PLELayer",)


class PLELayer(spx.Module):
    """Inject hashed n-gram features into every hyper-connection residual stream.

    Reference math (HF ``Qwen4MoeTextPLELayer`` / ``Qwen4ExpTextPLELayer``): the
    token n-gram embedding is projected to one key per residual stream and a
    shared value; the normed stream activations gate those values through a
    clamped signed-square-root score; a dilated depthwise causal convolution
    over the normed gated values adds local lexical context. Output width is
    ``hc_count * hidden_size`` - added to all flattened residual streams by the
    caller.

    Attributes:
        ple_embedding: Hashed n-gram lookup table (:class:`NGramEmbed`).
        key_proj: Column-parallel projection from ``ple_embed_dim`` to ``hc_count * hidden_size``.
        value_proj: Column-parallel projection from ``ple_embed_dim`` to ``hidden_size``.
        norm_key: Per-stream zero-centred grouped RMSNorm over projected keys.
        norm_query: Per-stream zero-centred grouped RMSNorm over input streams.
        norm_conv: Per-stream zero-centred grouped RMSNorm feeding the dilated conv.
        conv1d: Depthwise dilated causal convolution kernel ``[K, 1, hc_count * hidden_size]``.
    """

    def __init__(
        self,
        config: tp.Any,
        layer_idx: int,
        ple_layer_index: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Build the PLE block for 0-indexed decoder layer ``layer_idx``.

        Args:
            config: Text model configuration carrying ``hidden_size``, ``hc_count``,
                ``ple_embed_dim``, ``ple_conv_kernel_size``, ``ngram_size``,
                ``rms_norm_eps``, ``initializer_range``, and :class:`NGramEmbed` fields.
            layer_idx: 0-indexed decoder layer index.
            ple_layer_index: Ordinal of this PLE layer among all PLE layers
                (shifts per-head n-gram primes and multipliers).
            dtype: Activation compute dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Storage dtype for dense projections, norms, and conv kernel.
                Defaults to ``jnp.bfloat16``.
            precision: Matrix multiplication precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
        # Deferred import: easydel.infra.utils imports easydel.layers at module load.
        from easydel.infra.utils import ArrayParam

        self.config = config
        self.layer_idx = layer_idx
        self.ple_layer_index = ple_layer_index
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.dtype = dtype
        self.param_dtype = param_dtype
        hc_hidden = self.hidden_size * self.hc_count
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation

        table_dtype = getattr(config, "ngram_table_dtype", None)
        if table_dtype:
            # fp8 checkpoint tables stay fp8 in HBM; the scale is applied at
            # gather time (see ``NGramEmbed.lookup``). Note the checkpoint stores
            # float8_e4m3fn, so the config value must name that grid explicitly
            # ("fp8" would resolve to e5m2).
            from eformer.mpric.dtypes.precision_types import STRING_TO_DTYPE_MAP

            table_param_dtype = STRING_TO_DTYPE_MAP[str(table_dtype)]
        else:
            table_param_dtype = param_dtype
        self.ple_embedding = NGramEmbed(
            config,
            embedding_dim=config.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            dtype=dtype,
            param_dtype=table_param_dtype,
            rngs=rngs,
        )
        linear = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.key_proj = ColumnParallelLinear(config.ple_embed_dim, hc_hidden, **linear)
        self.value_proj = ColumnParallelLinear(config.ple_embed_dim, self.hidden_size, **linear)
        norm = partial(
            RMSNorm,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=self.hidden_size,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        self.norm_key = norm(hc_hidden)
        self.norm_query = norm(hc_hidden)
        self.norm_conv = norm(hc_hidden)

        # Depthwise dilated causal conv; HIO layout so the checkpoint's
        # [C, 1, K] maps with a (2, 1, 0) transpose. Zero-init per reference.
        self.conv1d = ArrayParam.bound(
            shape=(self.conv_kernel_size, 1, hc_hidden),
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.parameters,
            sharding=sharding_for_layout(Replicated),
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rule for the PLE depthwise conv kernel.

        The checkpoint stores ``ple.conv1d.weight`` in PyTorch's ``[C, 1, K]``
        layout while the EasyDeL kernel is HIO ``[K, 1, C]``; the rule
        transposes on load and back on export.
        """

        def _permute(tensor: tp.Any) -> tp.Any:
            return tensor.permute(2, 1, 0).contiguous()

        def _inverse(kernel: tp.Any) -> tp.Any:
            return kernel.permute(2, 1, 0).contiguous()

        return {
            "conv1d.weight$": {
                "splits": [{"name": "conv1d", "spliter": _permute}],
                "inverse_spliter": _inverse,
            },
        }

    def _resolve_gpu_conv_sharding(
        self,
        hidden_states: Array,
        *,
        batch_size: int,
        channels: int,
        segment_ids: Array | None = None,
    ) -> tuple[bool, tp.Any, tuple[tp.Any, ...] | None, tp.Any]:
        """Resolve safe single-GPU or ``shard_map`` placement for public ``causal_conv1d``."""
        from jax.sharding import AxisType, NamedSharding, PartitionSpec
        from spectrax import common_types

        from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh

        check_arrs = (
            (hidden_states, self.conv1d.value)
            if segment_ids is None
            else (hidden_states, self.conv1d.value, segment_ids)
        )
        for arr in check_arrs:
            if isinstance(arr, jax.core.Tracer) and type(arr).__name__ in ("BatchTracer", "JVPTracer"):
                return False, None, None, None

        def _get_sharding(arr: tp.Any) -> tp.Any:
            sh = getattr(arr, "sharding", None)
            if sh is None:
                aval = getattr(arr, "aval", None)
                sh = getattr(aval, "sharding", None) if aval is not None else None
            return sh

        def _pad_entries(sharding: tp.Any, ndim: int) -> tuple[tp.Any, ...] | None:
            if not isinstance(sharding, NamedSharding):
                return None
            entries = tuple(sharding.spec)
            if len(entries) < ndim:
                entries = entries + (None,) * (ndim - len(entries))
            return entries[:ndim]

        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            has_live_auto = any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
            if has_live_auto:
                return False, None, None, None
            return True, None, None, None

        raw_mesh = getattr(self.config, "mesh", None)
        stage_mesh = resolve_stage_mesh(raw_mesh, arr=hidden_states) if raw_mesh is not None else None
        jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh) if stage_mesh is not None else None
        x_sharding = _get_sharding(hidden_states)

        active_mesh = jax_mesh if (jax_mesh is not None and int(getattr(jax_mesh, "size", 1)) > 1) else None
        if active_mesh is None and isinstance(x_sharding, NamedSharding):
            cand = getattr(x_sharding, "mesh", None)
            if cand is not None and int(getattr(cand, "size", 1)) > 1:
                active_mesh = cand
        if active_mesh is None and not ambient.empty and int(getattr(ambient, "size", 1)) > 1:
            active_mesh = ambient

        if active_mesh is None or int(getattr(active_mesh, "size", 1)) <= 1:
            num_devs = getattr(x_sharding, "num_devices", 1) if x_sharding is not None else 1
            if int(num_devs) > 1:
                return False, None, None, None
            return True, None, None, None

        axis_types = getattr(active_mesh, "axis_types", None)
        axis_names = getattr(active_mesh, "axis_names", ())
        mesh_shape = getattr(active_mesh, "shape", {})
        all_explicit = bool(
            axis_types is not None
            and all(
                at in (AxisType.Explicit, AxisType.Manual)
                for nm, at in zip(axis_names, axis_types, strict=True)
                if int(mesh_shape.get(nm, 1)) > 1
            )
        )
        is_concrete_named = (
            isinstance(hidden_states, jax.Array)
            and not isinstance(hidden_states, jax.core.Tracer)
            and isinstance(x_sharding, NamedSharding)
        )

        w_sharding = _get_sharding(self.conv1d.value)
        w_entries = _pad_entries(w_sharding, 3)  # conv1d kernel is [K, 1, C] -> transposed [C, K]
        seg_sharding = _get_sharding(segment_ids) if segment_ids is not None else None
        seg_entries = _pad_entries(seg_sharding, 2) if segment_ids is not None else None

        axis_type_map = dict(zip(axis_names, axis_types, strict=True)) if axis_types is not None else {}

        def _entry_is_explicit(entry: tp.Any) -> bool:
            if entry is None:
                return False
            names = entry if isinstance(entry, tuple) else (entry,)
            return any(axis_type_map.get(nm) in (AxisType.Explicit, AxisType.Manual) for nm in names)

        def _aux_shardings_compatible(b_ax: tp.Any, c_ax: tp.Any) -> bool:
            c_explicit = all_explicit or _entry_is_explicit(c_ax)
            b_explicit = all_explicit or _entry_is_explicit(b_ax)
            if w_entries is not None:
                # Kernel dim 0 (K) and dim 1 (1) must stay replicated; dim 2 (C) feeds axis 0 of weight_cw.
                if w_entries[0] is not None or w_entries[1] is not None:
                    return False
                if c_explicit or _entry_is_explicit(w_entries[2]):
                    if w_entries[2] != c_ax:
                        return False
                elif c_ax is not None and w_entries[2] is not None and w_entries[2] != c_ax:
                    return False
            elif c_explicit and c_ax is not None:
                return False

            if segment_ids is not None:
                if seg_entries is not None:
                    if seg_entries[1] is not None:
                        return False
                    if b_explicit or _entry_is_explicit(seg_entries[0]):
                        if seg_entries[0] != b_ax:
                            return False
                    elif seg_entries[0] is not None and seg_entries[0] != b_ax:
                        return False
                elif b_explicit and b_ax is not None:
                    return False
            return True

        if isinstance(x_sharding, NamedSharding) and (all_explicit or is_concrete_named):
            entries = tuple(x_sharding.spec)
            if len(entries) < 3:
                entries = entries + (None,) * (3 - len(entries))
            x_spec = PartitionSpec(*entries[:3])
            if x_spec[1] is not None:
                return False, None, None, None
            for dim_sz, entry in zip((batch_size, int(hidden_states.shape[1]), channels), x_spec, strict=True):
                if entry is None:
                    continue
                names = entry if isinstance(entry, tuple) else (entry,)
                prod = 1
                for nm in names:
                    if nm not in mesh_shape:
                        return False, None, None, None
                    prod *= int(mesh_shape[nm])
                if prod > 1 and dim_sz % prod != 0:
                    return False, None, None, None
            b_ax, c_ax = x_spec[0], x_spec[2]
            if not _aux_shardings_compatible(b_ax, c_ax):
                return False, None, None, None
            in_specs = (x_spec, PartitionSpec(c_ax, None), None, None, PartitionSpec(b_ax, None))
            return True, active_mesh, in_specs, x_spec

        resolver = getattr(self.config, "runtime_sharding_resolver", None)
        if resolver is None or stage_mesh is None:
            return False, None, None, None

        h_spec = resolver.with_mesh(stage_mesh).resolve(
            dynamic_axes=common_types.HiddenStateSharding,
            shape=hidden_states.shape,
        )
        if len(h_spec) != 3 or int(mesh_axis_size(stage_mesh, h_spec[1])) > 1:
            return False, None, None, None
        cand_b_ax, cand_c_ax = h_spec[0], h_spec[2]
        b_size = int(mesh_axis_size(stage_mesh, cand_b_ax))
        c_size = int(mesh_axis_size(stage_mesh, cand_c_ax))
        if (b_size > 1 and batch_size % b_size != 0) or (c_size > 1 and channels % c_size != 0):
            return False, None, None, None
        b_ax = cand_b_ax if b_size > 1 else None
        c_ax = cand_c_ax if c_size > 1 else None
        if not _aux_shardings_compatible(b_ax, c_ax):
            return False, None, None, None
        x_spec = PartitionSpec(b_ax, None, c_ax)
        in_specs = (x_spec, PartitionSpec(c_ax, None), None, None, PartitionSpec(b_ax, None))
        return True, active_mesh, in_specs, x_spec

    def _short_conv(
        self,
        hidden_states: Float[Array, "batch seq channels"],
        conv_state: Float[Array, "batch channels state"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
        context_segment_ids: Int[Array, "batch ctx"] | None = None,
    ) -> tuple[Array, Array]:
        """Dilated causal depthwise conv + SiLU, with optional carried state.

        Args:
            hidden_states: Input tensor ``[batch, seq, channels]``.
            conv_state: Previous ``[batch, channels, state_len]`` window
                (cached decode/prefill), or ``None`` (stateless prefill pads with zeros).
            segment_ids: Optional packed-document segment IDs ``[batch, seq]``.
            context_segment_ids: Carried n-gram segment context whose last entry
                labels retained conv inputs when segment masking is requested.

        Returns:
            Tuple ``(out, new_state)`` containing the SiLU-activated conv output
            ``[batch, seq, channels]`` and the trailing float32 state window
            ``[batch, channels, state_len]``.
        """
        batch, seq_len, channels = hidden_states.shape
        state_len = self.short_conv_state_len

        if conv_state is None:
            # Stateless training/prefill path: keep ``hidden_states`` in its
            # native activation dtype, preserve sequence length across SP
            # ranks via 1-hop ``ppermute`` left-halo exchange, and slice only
            # the trailing ``state_len`` window for ``new_state``. On NVIDIA
            # GPU without active SP, dispatch to public ``ejkernel.modules.causal_conv1d``
            # to fuse dilated depthwise conv + SiLU in native dtype without an
            # intermediate fp32 copy.
            from easydel.infra.sequence_packing import resolve_sp_halo_context

            extra_seq = ((segment_ids, 1),) if segment_ids is not None else ()
            _, active_sp, _, _ = resolve_sp_halo_context(
                hidden_states,
                seq_len,
                state_len,
                seq_dim=1,
                sp_axis="sp",
                extra_seq_arrays=extra_seq,
            )
            conv_activated: Array | None = None
            if (
                active_sp is None
                and jax.default_backend() == "gpu"
                and self.conv_kernel_size >= 1
                and self.conv_dilation >= 1
                and hidden_states.dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
            ):
                eligible, conv_mesh, conv_in_specs, conv_out_specs = self._resolve_gpu_conv_sharding(
                    hidden_states,
                    batch_size=batch,
                    channels=channels,
                    segment_ids=segment_ids,
                )
                if eligible:
                    from ejkernel.modules import causal_conv1d

                    weight_cw = self.conv1d.value[:, 0, :].T
                    if weight_cw.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
                        weight_cw = weight_cw.astype(jnp.float32)
                    conv_activated = causal_conv1d(
                        hidden_states,
                        weight_cw,
                        bias=None,
                        conv_state=None,
                        segment_ids=segment_ids,
                        dilation=self.conv_dilation,
                        activation="silu",
                        return_conv_state=False,
                        mesh=conv_mesh,
                        in_specs=conv_in_specs,
                        out_specs=conv_out_specs,
                    )
            if conv_activated is None:
                # Lazy import: easydel.layers.linear_attention imports easydel.operations -> easydel.caching.
                from easydel.layers.linear_attention import (
                    dilated_depthwise_causal_conv,
                    packed_depthwise_causal_conv,
                )

                kernel = self.conv1d.value.astype(jnp.float32)  # [K, 1, C]
                if segment_ids is not None:
                    out = packed_depthwise_causal_conv(hidden_states, kernel, segment_ids, self.conv_dilation)
                else:
                    out = dilated_depthwise_causal_conv(hidden_states, kernel, dilation=self.conv_dilation)
                conv_activated = jax.nn.silu(out).astype(hidden_states.dtype)
            if state_len == 0:
                new_state = jnp.zeros((batch, channels, 0), dtype=jnp.float32)
            elif seq_len >= state_len:
                new_state = hidden_states[:, -state_len:, :].transpose(0, 2, 1).astype(jnp.float32)
            else:
                tail = hidden_states.transpose(0, 2, 1).astype(jnp.float32)
                new_state = jnp.pad(tail, ((0, 0), (0, 0), (state_len - seq_len, 0)))

            if segment_ids is not None and state_len > 0:
                previous_segment = (
                    context_segment_ids[:, -1:]
                    if context_segment_ids is not None and context_segment_ids.shape[1]
                    else jnp.full((batch, 1), -1, segment_ids.dtype)
                )
                if seq_len >= state_len:
                    state_segments = segment_ids[:, -state_len:]
                else:
                    state_segments = jnp.concatenate(
                        [jnp.broadcast_to(previous_segment, (batch, state_len - seq_len)), segment_ids],
                        axis=1,
                    )
                new_state = jnp.where(
                    ((state_segments == segment_ids[:, -1:]) & (segment_ids[:, -1:] >= 0))[:, None, :],
                    new_state,
                    0.0,
                )
            return conv_activated, new_state

        kernel = self.conv1d.value.astype(jnp.float32)  # [K, 1, C]

        x = hidden_states.transpose(0, 2, 1).astype(jnp.float32)  # [B, C, S]
        x_full = jnp.concatenate([conv_state.astype(jnp.float32), x], axis=-1)
        new_state = jax.lax.dynamic_slice(x_full, (0, 0, x_full.shape[-1] - state_len), (batch, channels, state_len))
        full_segments = None
        if segment_ids is not None:
            # Cached windows retain only the latest document's inputs. Its id
            # is already carried by the n-gram context, so no wider cache or
            # new cache leaf is needed to mask taps across chunk boundaries.
            previous_segment = (
                context_segment_ids[:, -1:]
                if context_segment_ids is not None and context_segment_ids.shape[1]
                else jnp.full((batch, 1), -1, segment_ids.dtype)
            )
            full_segments = jnp.concatenate(
                [jnp.broadcast_to(previous_segment, (batch, state_len)), segment_ids], axis=1
            )

        # Compute only new-token outputs, not the carried history's outputs.
        # Static tap slices keep one-token decode work bounded and preserve
        # exact fp32 arithmetic across both segmented and unsegmented paths.
        out = jnp.zeros((batch, seq_len, channels), jnp.float32)
        for kernel_idx in range(self.conv_kernel_size):
            start = kernel_idx * self.conv_dilation
            shifted = x_full[:, :, start : start + seq_len].transpose(0, 2, 1)
            if segment_ids is not None and full_segments is not None:
                source_segments = full_segments[:, start : start + seq_len]
                valid = (segment_ids >= 0) & (source_segments == segment_ids)
                shifted = jnp.where(valid[..., None], shifted, 0.0)
            out = out + shifted * kernel[kernel_idx, 0]

        if segment_ids is not None and full_segments is not None:
            state_segments = full_segments[:, -state_len:] if state_len else full_segments[:, :0]
            new_state = jnp.where(
                ((state_segments == segment_ids[:, -1:]) & (segment_ids[:, -1:] >= 0))[:, None, :],
                new_state,
                0.0,
            )
        return jax.nn.silu(out).astype(hidden_states.dtype), new_state

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hc*hidden"],
        input_ids: Int[Array, "batch seq"],
        conv_mask: Bool[Array, "batch seq"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
        ple_token_context: Int[Array, "batch ctx"] | None = None,
        ple_segment_context: Int[Array, "batch ctx"] | None = None,
        ple_conv_state: Float[Array, "batch channels state"] | None = None,
        packed_query_start_loc: Int[Array, " rows_plus_one"] | None = None,
    ) -> tuple[Array, Array, Array, Array | None]:
        """Compute the additive PLE residual update and updated continuation states.

        Args:
            hidden_states: Flattened residual streams ``[B, T, hc * hidden]``.
            input_ids: Token ids for the n-gram hash (padding already replaced
                by EOS by the caller).
            conv_mask: Optional padding mask; padded positions are zeroed before
                the dilated conv so padding does not leak into active tokens.
            segment_ids: Optional packed-document segment IDs ``[B, T]``.
            ple_token_context: Carried ``ngram_size - 1`` token ids (cached decode).
            ple_segment_context: Carried segment labels for ``ple_token_context``.
            ple_conv_state: Carried dilated conv input window (cached decode).
            packed_query_start_loc: Optional eSurge packed cumulative token starts
                ``[num_reqs + 1]`` when batch row 0 packs multiple requests.

        Returns:
            Tuple ``(output, new_token_context, new_conv_state, new_segment_context)``
            carrying the additive stream update ``[B, T, hc * hidden]`` and
            updated PLE cache sidecars.
        """
        compute_token_context = ple_token_context
        compute_segment_context = ple_segment_context
        compute_conv_state = ple_conv_state
        batch, seq = input_ids.shape
        starts: Array | None = None
        request_rows: Array | None = None
        local_index: Array | None = None

        if packed_query_start_loc is None:
            embeddings = self.ple_embedding(
                input_ids,
                context=compute_token_context,
                segment_ids=segment_ids,
                context_segment_ids=compute_segment_context,
            )
        else:
            # Lazy import: easydel.layers.compressed_window imports easydel.operations.
            from easydel.layers.compressed_window import packed_row_of_token

            # eSurge packs multiple request chunks into batch row zero. Build
            # one short chronological n-gram window per token, seeding tokens
            # before each chunk start from that request's recurrent context.
            starts = packed_query_start_loc[:-1].astype(jnp.int32)
            token_index = jnp.arange(seq, dtype=jnp.int32)
            request_rows = packed_row_of_token(packed_query_start_loc, token_index)
            local_index = token_index - starts[request_rows]
            offsets = (
                local_index[:, None]
                - self.ple_embedding.context_len
                + jnp.arange(self.ple_embedding.ngram_size, dtype=jnp.int32)[None, :]
            )
            current_index = starts[request_rows, None] + jnp.maximum(offsets, 0)
            current_tokens = jnp.take(input_ids[0], jnp.clip(current_index, 0, seq - 1), axis=0)
            if compute_token_context is None:
                compute_token_context = jnp.full(
                    (starts.shape[0], self.ple_embedding.context_len),
                    self.ple_embedding.eos_token_id,
                    input_ids.dtype,
                )
            prior_index = jnp.clip(self.ple_embedding.context_len + offsets, 0, self.ple_embedding.context_len - 1)
            prior_tokens = jnp.take_along_axis(compute_token_context[request_rows], prior_index, axis=1)
            if compute_segment_context is not None:
                prior_segments = jnp.take_along_axis(compute_segment_context[request_rows], prior_index, axis=1)
                # Cleared cache slots contain zero token storage, not a real
                # token-zero prefix. Invalid history uses the same EOS padding
                # as an uncached n-gram lookup (EOS need not be zero).
                prior_tokens = jnp.where(prior_segments >= 0, prior_tokens, self.ple_embedding.eos_token_id)
            token_windows = jnp.where(offsets >= 0, current_tokens, prior_tokens)
            window_segments = jnp.broadcast_to(request_rows[:, None], token_windows.shape).astype(jnp.int32)
            rows = self.ple_embedding.hash_ids(token_windows, segment_ids=window_segments)[:, -1:]
            embeddings = self.ple_embedding.lookup(rows).reshape(1, seq, -1)

        ctx = self.ple_embedding.context_len
        history = (
            jnp.concatenate([compute_token_context, input_ids], axis=1)
            if compute_token_context is not None and packed_query_start_loc is None
            else input_ids
        )
        if history.shape[1] < ctx:
            history = jnp.pad(
                history, ((0, 0), (ctx - history.shape[1], 0)), constant_values=self.ple_embedding.eos_token_id
            )
        new_context = history[:, -ctx:] if ctx else history[:, :0]
        last_live = None
        if conv_mask is not None and packed_query_start_loc is None:
            token_index = jnp.arange(seq, dtype=jnp.int32)[None, :]
            last_live = jnp.max(jnp.where(conv_mask, token_index, -1), axis=1)
            if ctx:
                history_prefix = history.shape[1] - seq
                tail_index = history_prefix + last_live[:, None] + 1 - ctx + jnp.arange(ctx, dtype=jnp.int32)[None, :]
                gathered = jnp.take_along_axis(history, jnp.clip(tail_index, 0, history.shape[1] - 1), axis=1)
                gathered = jnp.where(tail_index >= 0, gathered, self.ple_embedding.eos_token_id)
                fallback = (
                    ple_token_context
                    if ple_token_context is not None
                    else jnp.full_like(gathered, self.ple_embedding.eos_token_id)
                )
                new_context = jnp.where((last_live >= 0)[:, None], gathered, fallback)
        if segment_ids is None:
            new_segment_context = None
        else:
            segment_history = (
                jnp.concatenate([compute_segment_context, segment_ids], axis=1)
                if compute_segment_context is not None and packed_query_start_loc is None
                else segment_ids
            )
            if segment_history.shape[1] < ctx:
                segment_history = jnp.pad(
                    segment_history, ((0, 0), (ctx - segment_history.shape[1], 0)), constant_values=-1
                )
            new_segment_context = segment_history[:, -ctx:] if ctx else segment_history[:, :0]
            if last_live is not None and ctx:
                segment_prefix = segment_history.shape[1] - seq
                tail_index = segment_prefix + last_live[:, None] + 1 - ctx + jnp.arange(ctx, dtype=jnp.int32)[None, :]
                gathered_segments = jnp.take_along_axis(
                    segment_history, jnp.clip(tail_index, 0, segment_history.shape[1] - 1), axis=1
                )
                gathered_segments = jnp.where(tail_index >= 0, gathered_segments, -1)
                fallback_segments = (
                    ple_segment_context if ple_segment_context is not None else jnp.full_like(gathered_segments, -1)
                )
                new_segment_context = jnp.where((last_live >= 0)[:, None], gathered_segments, fallback_segments)

        key_normed = self.norm_key(self.key_proj(embeddings)).reshape(batch, seq, self.hc_count, self.hidden_size)
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).reshape(batch, seq, self.hc_count, self.hidden_size)

        scale = jnp.asarray(math.sqrt(self.hidden_size), dtype=query_normed.dtype)
        gate = jnp.sum(key_normed * query_normed, axis=-1, keepdims=True) / scale
        gate = jnp.sqrt(jnp.maximum(jnp.abs(gate), 1e-6)) * jnp.sign(gate)
        gated_value = jax.nn.sigmoid(gate) * value[:, :, None, :]
        gated_flat = gated_value.reshape(batch, seq, -1)
        gated_normed = self.norm_conv(gated_flat)

        if conv_mask is not None:
            keep = conv_mask[:, :, None].astype(gated_flat.dtype)
            gated_flat = gated_flat * keep
            gated_normed = gated_normed * keep

        if packed_query_start_loc is None:
            conv_out, new_conv_state = self._short_conv(
                gated_normed,
                compute_conv_state,
                segment_ids=segment_ids,
                context_segment_ids=compute_segment_context,
            )
        else:
            # Same continuation rule for the dilated PLE depthwise convolution:
            # taps before a request chunk come from that request's saved state,
            # never from the preceding packed request.
            assert starts is not None and request_rows is not None and local_index is not None
            state_len = self.short_conv_state_len
            kernel_taps = jnp.arange(self.conv_kernel_size, dtype=jnp.int32) * self.conv_dilation
            conv_offsets = local_index[:, None] - state_len + kernel_taps[None, :]
            current_index = starts[request_rows, None] + jnp.maximum(conv_offsets, 0)
            current = jnp.take(gated_normed[0], jnp.clip(current_index, 0, seq - 1), axis=0)
            if state_len > 0:
                if compute_conv_state is None:
                    compute_conv_state = jnp.zeros((starts.shape[0], gated_normed.shape[-1], state_len), jnp.float32)
                prior_index = jnp.clip(state_len + conv_offsets, 0, state_len - 1)
                prior = jnp.take_along_axis(
                    compute_conv_state[request_rows].transpose(0, 2, 1),
                    prior_index[..., None],
                    axis=1,
                )
                windows = jnp.where(conv_offsets[..., None] >= 0, current, prior).astype(jnp.float32)
            else:
                if compute_conv_state is None:
                    compute_conv_state = jnp.zeros((starts.shape[0], gated_normed.shape[-1], 0), jnp.float32)
                windows = current.astype(jnp.float32)
            kernel = self.conv1d.value[:, 0, :].astype(jnp.float32)
            conv_out = jax.nn.silu(jnp.sum(windows * kernel[None, :, :], axis=1))[None].astype(hidden_states.dtype)
            new_conv_state = compute_conv_state
        if last_live is not None:
            state_len = self.short_conv_state_len
            old_state = (
                ple_conv_state.astype(jnp.float32)
                if ple_conv_state is not None
                else jnp.zeros((batch, gated_normed.shape[-1], state_len), jnp.float32)
            )
            if state_len > 0:
                raw_index = last_live[:, None] - state_len + 1 + jnp.arange(state_len, dtype=jnp.int32)[None, :]
                curr_index = jnp.clip(raw_index, 0, seq - 1)
                from_curr = (
                    jnp.take_along_axis(gated_normed, curr_index[..., None], axis=1)
                    .transpose(0, 2, 1)
                    .astype(jnp.float32)
                )
                if ple_conv_state is not None:
                    old_index = jnp.clip(state_len + raw_index, 0, state_len - 1)
                    from_old = jnp.take_along_axis(old_state, old_index[:, None, :], axis=2)
                else:
                    from_old = jnp.zeros_like(from_curr)
                gathered_state = jnp.where((raw_index >= 0)[:, None, :], from_curr, from_old)
                if segment_ids is not None:
                    previous_segment = (
                        compute_segment_context[:, -1:]
                        if compute_segment_context is not None and compute_segment_context.shape[1]
                        else jnp.full((batch, 1), -1, segment_ids.dtype)
                    )
                    curr_seg = jnp.take_along_axis(segment_ids, curr_index, axis=1)
                    gathered_segments = jnp.where(raw_index >= 0, curr_seg, previous_segment)
                    final_segment = jnp.take_along_axis(segment_ids, jnp.maximum(last_live, 0)[:, None], axis=1)
                    gathered_state = jnp.where(
                        ((gathered_segments == final_segment) & (final_segment >= 0))[:, None, :],
                        gathered_state,
                        0.0,
                    )
                new_conv_state = jnp.where((last_live >= 0)[:, None, None], gathered_state, old_state)
            else:
                new_conv_state = old_state
        if packed_query_start_loc is not None:
            # eSurge packs request tokens on the sequence axis (batch=1).
            # The PLE output above is segment-aware; gather each request's
            # finite token/conv tail into its persistent recurrent-cache row.
            assert starts is not None
            ends = packed_query_start_loc[1:].astype(jnp.int32)
            lengths = ends - starts

            def _packed_tail(source: Array, old: Array | None, width: int, fill: int) -> Array:
                offsets = lengths[:, None] - width + jnp.arange(width, dtype=jnp.int32)[None, :]
                current_index = starts[:, None] + jnp.maximum(offsets, 0)
                current = jnp.take(source[0], jnp.clip(current_index, 0, source.shape[1] - 1), axis=0)
                if old is None:
                    old = jnp.full((starts.shape[0], width, *source.shape[2:]), fill, source.dtype)
                old_index = jnp.clip(width + offsets, 0, width - 1)
                previous = jnp.take_along_axis(old, old_index[(...,) + (None,) * (old.ndim - 2)], axis=1)
                return jnp.where((offsets >= 0)[(...,) + (None,) * (current.ndim - 2)], current, previous)

            if ctx:
                new_context = _packed_tail(input_ids, ple_token_context, ctx, self.ple_embedding.eos_token_id)
                if segment_ids is not None:
                    new_segment_context = _packed_tail(segment_ids, ple_segment_context, ctx, -1)
            state_len = self.short_conv_state_len
            source = gated_normed.transpose(0, 2, 1).astype(jnp.float32)
            if state_len > 0:
                old = ple_conv_state
                offsets = lengths[:, None] - state_len + jnp.arange(state_len, dtype=jnp.int32)[None, :]
                current_index = starts[:, None] + jnp.maximum(offsets, 0)
                current = jnp.take(source[0], jnp.clip(current_index, 0, source.shape[-1] - 1), axis=1).transpose(
                    1, 0, 2
                )
                if old is None:
                    old = jnp.zeros((starts.shape[0], source.shape[1], state_len), jnp.float32)
                else:
                    old = old.astype(jnp.float32)
                old_index = jnp.clip(state_len + offsets, 0, state_len - 1)
                previous = jnp.take_along_axis(old, old_index[:, None, :], axis=2)
                new_conv_state = jnp.where((offsets >= 0)[:, None, :], current, previous)
            else:
                new_conv_state = jnp.zeros((starts.shape[0], source.shape[1], 0), jnp.float32)

        output = gated_flat + conv_out
        return output, new_context, new_conv_state, new_segment_context
