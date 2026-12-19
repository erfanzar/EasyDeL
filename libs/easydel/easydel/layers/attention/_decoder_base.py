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

"""Reusable transformer decoder layer helpers (:class:`BaseDecoderLayer`) and declarative base (:class:`TransformerDecoderLayer`)."""

from collections.abc import Callable
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.modeling_outputs import AttentionLayerOutput, DecoderLayerOutput
from easydel.infra.utils import blockwise_ffn as _blockwise_ffn
from easydel.layers.norms import LayerNorm, RMSNorm


class BaseDecoderLayer:
    """Static helper collection for pre-norm residual attention/MLP blocks and output sharding."""

    @staticmethod
    def pre_norm_residual_attn(
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        attention_module: Callable,
        norm_module: Callable,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        checkpoint_names: tuple[str, str] = ("norm", "residual"),
        checkpoint_norm: bool = True,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> (
        tuple[Float[Array, "batch seq_len hidden_dim"], AttentionLayerOutput]
        | tuple[Float[Array, "batch seq_len hidden_dim"], AttentionLayerOutput, tuple | None]
    ):
        """Run pre-LN attention sub-block ``h = h + attn(norm(h))`` with remat ``checkpoint_name`` tags."""
        norm_name: str
        residual_name: str
        norm_name, residual_name = checkpoint_names

        normed: Float[Array, "batch_size seq_len hidden_dim"] = norm_module(hidden_states)
        if checkpoint_norm:
            normed = checkpoint_name(normed, norm_name)

        attn_kwargs: dict[str, object] = {}
        if shared_global_kv is not None:
            attn_kwargs["shared_global_kv"] = shared_global_kv
        if return_shared_kv:
            attn_kwargs["return_shared_kv"] = True

        attn_res = attention_module(
            normed,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            **attn_kwargs,
        )
        if return_shared_kv:
            attn_outputs, captured_kv = attn_res
        else:
            attn_outputs, captured_kv = attn_res, None

        residual_added: Float[Array, "batch_size seq_len hidden_dim"] = hidden_states + attn_outputs.attention_output
        hidden_states_updated: Float[Array, "batch_size seq_len hidden_dim"] = checkpoint_name(
            residual_added, residual_name
        )

        if return_shared_kv:
            return hidden_states_updated, attn_outputs, captured_kv
        return hidden_states_updated, attn_outputs

    @staticmethod
    def pre_norm_residual_mlp(
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mlp_module: Callable,
        norm_module: Callable,
        use_scan: bool = False,
        scan_chunk_size: int = 1024,
        checkpoint_names: tuple[str, str] = ("norm", "residual"),
        checkpoint_norm: bool = True,
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Run pre-LN MLP sub-block ``h = h + mlp(norm(h))`` with optional :func:`blockwise_ffn` scan."""
        norm_name: str
        residual_name: str
        norm_name, residual_name = checkpoint_names

        normed: Float[Array, "batch_size seq_len hidden_dim"] = norm_module(hidden_states)
        if checkpoint_norm:
            normed = checkpoint_name(normed, norm_name)

        # Apply MLP (with optional scan)
        mlp_output: Float[Array, "batch_size seq_len hidden_dim"]
        if use_scan:
            mlp_output = blockwise_ffn(mlp_module, normed, scan_chunk_size)
        else:
            mlp_output = mlp_module(normed)

        residual_added: Float[Array, "batch_size seq_len hidden_dim"] = hidden_states + mlp_output
        hidden_states_updated: Float[Array, "batch_size seq_len hidden_dim"] = checkpoint_name(
            residual_added, residual_name
        )

        return hidden_states_updated

    @staticmethod
    def apply_output_sharding(
        hidden_states: Float[Array, "batch seq_len hidden_dim"], partition_manager
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply canonical ``HiddenStateSharding`` constraint to decoder-layer output."""
        return cast(
            Array,
            apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=partition_manager,
            ),
        )

    @staticmethod
    def standard_decoder_layer_call(
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        attention_module: Callable,
        mlp_module: Callable,
        input_norm: Callable,
        post_attn_norm: Callable,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type:ignore
        partition_manager,
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        use_scan_mlp: bool = False,
        scan_mlp_chunk_size: int = 1024,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Execute a full pre-LN decoder block (attention + MLP + output sharding)."""
        # Attention with pre-norm residual
        hidden_states_after_attn: Float[Array, "batch_size seq_len hidden_dim"]
        attn_outputs: AttentionLayerOutput
        captured_kv = None
        pre_norm_res = BaseDecoderLayer.pre_norm_residual_attn(
            hidden_states,
            attention_module,
            input_norm,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            checkpoint_names=("attn_norm", "attn_residual"),
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        if return_shared_kv:
            hidden_states_after_attn, attn_outputs, captured_kv = pre_norm_res
        else:
            hidden_states_after_attn, attn_outputs = pre_norm_res

        hidden_states_after_mlp: Float[Array, "batch_size seq_len hidden_dim"] = BaseDecoderLayer.pre_norm_residual_mlp(
            hidden_states_after_attn,
            mlp_module,
            post_attn_norm,
            use_scan_mlp,
            scan_mlp_chunk_size,
            checkpoint_names=("mlp_norm", "mlp_residual"),
        )

        hidden_states_sharded: Float[Array, "batch_size seq_len hidden_dim"] = BaseDecoderLayer.apply_output_sharding(
            hidden_states_after_mlp, partition_manager
        )

        output: DecoderLayerOutput = DecoderLayerOutput(
            hidden_states=hidden_states_sharded,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )
        if return_shared_kv:
            return output, captured_kv
        return output


def blockwise_ffn(
    mlp_module: Callable,
    inputs: Float[Array, "batch_size seq_len hidden_dim"],
    chunk_size: int = 1024,
) -> Float[Array, "batch_size seq_len hidden_dim"]:
    """Apply MLP block-wise for memory efficiency.

    Processes the input in chunks along the sequence dimension to reduce
    peak memory usage during training. This is particularly useful for
    long sequences where the MLP intermediate states can be very large.

    The function splits the sequence into chunks, applies the MLP to each
    chunk independently, and concatenates the results. This trades off
    some computational efficiency for reduced memory footprint.

    Args:
        mlp_module: MLP module (callable) to apply. Should accept input
            tensors of shape [batch, seq_chunk, hidden_dim] and return
            tensors of the same shape.
        inputs: Input tensor with shape [batch_size, seq_len, hidden_dim].
        chunk_size: Maximum size of chunks along the sequence dimension.
            Defaults to 1024. Smaller values use less memory but may be
            slower due to increased loop overhead.

    Returns:
        MLP output tensor with shape [batch_size, seq_len, hidden_dim],
        equivalent to mlp_module(inputs) but computed with lower peak memory.

    Example:
        >>> # Standard MLP application
        >>> mlp_out = mlp(hidden_states)  # May OOM on long sequences
        >>>
        >>> # Block-wise for memory efficiency
        >>> mlp_out = blockwise_ffn(mlp, hidden_states, chunk_size=512)

    Note:
        If the sequence length is less than or equal to chunk_size, the
        MLP is applied directly without chunking for efficiency.

    Warning:
        The mlp_module should be stateless or handle batched computation
        correctly, as different chunks are processed independently.
    """
    return _blockwise_ffn(mlp_module, inputs, chunk_size)


NormTopology = Literal["pre", "sandwich_4norm", "post", "post_residual", "parallel"]


class TransformerDecoderLayer(spx.Module):
    """Declarative transformer decoder block supporting all standard norm/residual topologies.

    Subclasses declare their attention, MLP, norm classes, topology, and exact
    ``spx.Module`` attribute names via class attributes (or override the
    ``_build_*`` / ``_resolve_*`` hooks) while preserving bit-for-bit identical
    checkpoint parameter paths and forward semantics.

    Supported ``_norm_topology`` modes:
        - ``"pre"``: ``x = x + d(s * attn(pre_norm(x)))``,
          ``x = x + d(s * mlp(mlp_pre_norm(x)))``.
        - ``"sandwich_4norm"``: ``x = x + attn_post_norm(attn(attn_pre_norm(x)))``,
          ``x = x + mlp_post_norm(mlp(mlp_pre_norm(x)))`` (Gemma2/3, GLM4, Xerxes/2).
        - ``"post"``: ``x = x + attn_post_norm(attn(x))``,
          ``x = x + mlp_post_norm(mlp(x))`` (Olmo2/3, Exaone4).
        - ``"post_residual"``: ``x = attn_pre_norm(x + d(attn(x)))``,
          ``x = mlp_pre_norm(x + d(mlp(x)))`` (OPT-350M post-LN).
        - ``"parallel"``: ``attn_in = attn_pre_norm(x)``,
          ``mlp_in = mlp_pre_norm(x)`` if dual-norm else ``attn_in``,
          ``x = x + d(attn(attn_in)) + d(mlp(mlp_in))`` (Cohere/2, Phi, GPT-J,
          StableLM, GPT-NeoX, Falcon).
    """

    _norm_topology: NormTopology = "pre"
    _parallel_dual_norm: bool = False

    _attn_class: type[spx.Module] | None = None
    _mlp_class: type[spx.Module] | None = None
    _norm_class: type[spx.Module] | None = None

    _attn_takes_layer_idx: bool = True
    _mlp_takes_layer_idx: bool = False

    _norm_eps_attr: str = "rms_norm_eps"
    _norm_dim_attr: str = "hidden_size"

    _attn_attr: str = "self_attn"
    _mlp_attr: str = "mlp"
    _attn_pre_norm_attr: str | None = "input_layernorm"
    _attn_post_norm_attr: str | None = None
    _mlp_pre_norm_attr: str | None = "post_attention_layernorm"
    _mlp_post_norm_attr: str | None = None

    _resid_dropout_attr: str | None = None
    _attn_resid_dropout_attr: str | None = None
    _mlp_resid_dropout_attr: str | None = None
    _resid_dropout_rate_attr: str | None = None
    _attn_resid_dropout_rate_attr: str | None = None
    _mlp_resid_dropout_rate_attr: str | None = None

    _resid_scale_attr: str | None = None
    _apply_norm_sharding: bool = False
    _apply_mid_sharding: bool = False
    _apply_output_sharding: bool = True
    _checkpoint_residual: bool = True
    _checkpoint_layer_output: bool = True
    _pass_alibi: bool = False
    _default_dtype: jnp.dtype = jnp.bfloat16
    _default_param_dtype: jnp.dtype = jnp.bfloat16
    _default_precision: jax.lax.PrecisionLike = None

    def __init__(
        self,
        config: Any,
        layer_idx: int = 0,
        dtype: jnp.dtype | None = None,
        param_dtype: jnp.dtype | None = None,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the decoder layer components under their configured attribute names."""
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

        setattr(self, self._attn_attr, self._build_attention(config, layer_idx, dtype, param_dtype, precision, rngs))
        setattr(self, self._mlp_attr, self._build_mlp(config, layer_idx, dtype, param_dtype, precision, rngs))

        created_norms: set[str] = set()
        for role, attr in (
            ("attn_pre", self._attn_pre_norm_attr),
            ("attn_post", self._attn_post_norm_attr),
            ("mlp_pre", self._mlp_pre_norm_attr),
            ("mlp_post", self._mlp_post_norm_attr),
        ):
            if attr is not None and attr not in created_norms and self._should_create_norm(role):
                setattr(self, attr, self._build_norm(config, dtype, param_dtype, rngs, role=role))
                created_norms.add(attr)

        if self._resid_dropout_attr is not None:
            rate = float(getattr(config, self._resid_dropout_rate_attr, 0.0)) if self._resid_dropout_rate_attr else 0.0
            setattr(self, self._resid_dropout_attr, spx.nn.Dropout(rate=rate, rngs=rngs))
        if self._attn_resid_dropout_attr is not None:
            rate_attr = self._attn_resid_dropout_rate_attr or self._resid_dropout_rate_attr
            rate = float(getattr(config, rate_attr, 0.0)) if rate_attr else 0.0
            setattr(self, self._attn_resid_dropout_attr, spx.nn.Dropout(rate=rate, rngs=rngs))
        if self._mlp_resid_dropout_attr is not None:
            rate_attr = self._mlp_resid_dropout_rate_attr or self._resid_dropout_rate_attr
            rate = float(getattr(config, rate_attr, 0.0)) if rate_attr else 0.0
            setattr(self, self._mlp_resid_dropout_attr, spx.nn.Dropout(rate=rate, rngs=rngs))

        self._post_init(config, layer_idx, dtype, param_dtype, precision, rngs)

    def _post_init(
        self,
        config: Any,
        layer_idx: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Optional hook called at the end of ``__init__`` for subclass-specific setup."""

    def _should_create_norm(self, role: str) -> bool:
        """Return whether to instantiate the norm for ``role`` (override for conditional norms)."""
        del role
        return True

    def _build_attention(
        self,
        config: Any,
        layer_idx: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the attention submodule."""
        assert self._attn_class is not None, f"{type(self).__name__} must set _attn_class or override _build_attention"
        kwargs: dict[str, Any] = {
            "config": config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._attn_takes_layer_idx:
            kwargs["layer_idx"] = layer_idx
        return self._attn_class(**kwargs)

    def _build_mlp(
        self,
        config: Any,
        layer_idx: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the MLP / MoE submodule."""
        assert self._mlp_class is not None, f"{type(self).__name__} must set _mlp_class or override _build_mlp"
        kwargs: dict[str, Any] = {
            "config": config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._mlp_takes_layer_idx:
            kwargs["layer_idx"] = layer_idx
        return self._mlp_class(**kwargs)

    def _norm_kwargs(self, config: Any, role: str) -> dict[str, Any]:
        """Return extra keyword arguments for norm construction."""
        del config, role
        return {}

    def _build_norm(
        self,
        config: Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: spx.Rngs,
        *,
        role: str,
    ) -> spx.Module:
        """Construct a normalization submodule for ``role``."""
        norm_cls = self._norm_class or RMSNorm
        dim = getattr(config, self._norm_dim_attr)
        eps = getattr(config, self._norm_eps_attr, 1e-5)
        extra = self._norm_kwargs(config, role)
        if norm_cls is RMSNorm:
            return RMSNorm(dim=dim, eps=eps, dtype=dtype, param_dtype=param_dtype, **extra)
        if norm_cls is LayerNorm:
            return LayerNorm(dim, epsilon=eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs, **extra)
        return norm_cls(config, dtype=dtype, param_dtype=param_dtype, **extra)

    def _get_norm_topology(self) -> NormTopology:
        """Return the active norm/residual topology (override for config-dependent layouts)."""
        return self._norm_topology

    def _is_parallel_dual_norm(self) -> bool:
        """Return whether parallel mode normalizes attention and MLP with distinct norms."""
        return self._parallel_dual_norm

    def _resolve_frequencies(self, frequencies: Any, default_frequencies: Any = None) -> Any:
        """Select per-layer RoPE frequencies (override for hybrid/local-global RoPE)."""
        del default_frequencies
        return frequencies

    def _should_scan_mlp(self) -> bool:
        """Return whether to execute the MLP through ``blockwise_ffn``."""
        return bool(getattr(self.config, "use_scan_mlp", False))

    def _apply_hidden_sharding(self, hidden_states: Array) -> Array:
        return cast(
            Array,
            apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )

    def _apply_resid_scale(self, x: Array) -> Array:
        if self._resid_scale_attr is None:
            return x
        scale = getattr(self, self._resid_scale_attr, 1.0)
        return x if scale == 1.0 else scale * x

    def _apply_dropout(self, x: Array, branch: Literal["attn", "mlp"]) -> Array:
        specific_attr = self._attn_resid_dropout_attr if branch == "attn" else self._mlp_resid_dropout_attr
        attr = specific_attr or self._resid_dropout_attr
        if attr is None:
            return x
        drop = getattr(self, attr, None)
        return drop(x) if drop is not None else x

    def _add_residual(self, residual: Array, delta: Array) -> Array:
        out = residual + self._apply_resid_scale(delta)
        return checkpoint_name(out, "residual") if self._checkpoint_residual else out

    def _call_attention(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"] | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None,
        output_attentions: bool,
        frequencies: Any,
        *,
        alibi: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
        extra_attn_kwargs: dict[str, Any] | None = None,
    ) -> tuple[AttentionLayerOutput, tuple | None]:
        """Dispatch to the configured attention submodule."""
        attn = getattr(self, self._attn_attr)
        kwargs: dict[str, Any] = {}
        if self._pass_alibi or alibi is not None:
            kwargs["alibi"] = alibi
        if shared_global_kv is not None:
            kwargs["shared_global_kv"] = shared_global_kv
        if return_shared_kv:
            kwargs["return_shared_kv"] = True
        if extra_attn_kwargs:
            kwargs.update(extra_attn_kwargs)
        attn_res = attn(
            hidden_states,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            **kwargs,
        )
        if return_shared_kv:
            return attn_res[0], attn_res[1]
        return attn_res, None

    def _call_mlp(self, hidden_states: Array) -> tuple[Array, Array | None]:
        """Dispatch to the configured MLP/MoE submodule (with optional blockwise scan)."""
        mlp = getattr(self, self._mlp_attr)
        if self._should_scan_mlp():
            out = _blockwise_ffn(mlp, hidden_states, self.config.scan_mlp_chunk_size)
        else:
            out = mlp(hidden_states)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out, None

    def _resolve_norms(self):
        """Return ``(attn_pre_norm, attn_post_norm, mlp_pre_norm, mlp_post_norm)``."""
        return (
            getattr(self, self._attn_pre_norm_attr, None) if self._attn_pre_norm_attr else None,
            getattr(self, self._attn_post_norm_attr, None) if self._attn_post_norm_attr else None,
            getattr(self, self._mlp_pre_norm_attr, None) if self._mlp_pre_norm_attr else None,
            getattr(self, self._mlp_post_norm_attr, None) if self._mlp_post_norm_attr else None,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES = common_types.MODE_TRAIN,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Any = None,
        *,
        default_frequencies: Any = None,
        alibi: Array | None = None,
        output_router_logits: bool = False,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Execute one transformer decoder layer according to ``_get_norm_topology()``."""
        topology = self._get_norm_topology()
        resolved_freqs = self._resolve_frequencies(frequencies, default_frequencies)

        attn_pre_norm, attn_post_norm, mlp_pre_norm, mlp_post_norm = self._resolve_norms()

        router_logits: Array | None = None

        if topology == "parallel":
            residual = hidden_states
            attn_in = attn_pre_norm(hidden_states) if attn_pre_norm is not None else hidden_states
            if self._apply_norm_sharding:
                attn_in = self._apply_hidden_sharding(attn_in)
            if self._is_parallel_dual_norm() and mlp_pre_norm is not None:
                mlp_in = mlp_pre_norm(hidden_states)
            else:
                mlp_in = attn_in
            attn_outputs, captured_kv = self._call_attention(
                attn_in,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                resolved_freqs,
                alibi=alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            attn_out = self._apply_dropout(attn_outputs.attention_output, "attn")
            mlp_out, router_logits = self._call_mlp(mlp_in)
            mlp_out = self._apply_dropout(mlp_out, "mlp")
            hidden_states = self._add_residual(residual, attn_out + mlp_out)
        elif topology == "sandwich_4norm":
            residual = hidden_states
            attn_in = attn_pre_norm(hidden_states) if attn_pre_norm is not None else hidden_states
            if self._apply_norm_sharding:
                attn_in = self._apply_hidden_sharding(attn_in)
            attn_outputs, captured_kv = self._call_attention(
                attn_in,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                resolved_freqs,
                alibi=alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            attn_out = attn_outputs.attention_output
            if attn_post_norm is not None:
                attn_out = attn_post_norm(attn_out)
            hidden_states = self._add_residual(residual, self._apply_dropout(attn_out, "attn"))
            if self._apply_mid_sharding:
                hidden_states = self._apply_hidden_sharding(hidden_states)
            residual = hidden_states
            mlp_in = mlp_pre_norm(hidden_states) if mlp_pre_norm is not None else hidden_states
            mlp_out, router_logits = self._call_mlp(mlp_in)
            if mlp_post_norm is not None:
                mlp_out = mlp_post_norm(mlp_out)
            hidden_states = self._add_residual(residual, self._apply_dropout(mlp_out, "mlp"))
        elif topology == "post":
            residual = hidden_states
            attn_outputs, captured_kv = self._call_attention(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                resolved_freqs,
                alibi=alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            attn_out = attn_outputs.attention_output
            if attn_post_norm is not None:
                attn_out = attn_post_norm(attn_out)
            hidden_states = self._add_residual(residual, self._apply_dropout(attn_out, "attn"))
            if self._apply_mid_sharding:
                hidden_states = self._apply_hidden_sharding(hidden_states)
            residual = hidden_states
            mlp_out, router_logits = self._call_mlp(hidden_states)
            if mlp_post_norm is not None:
                mlp_out = mlp_post_norm(mlp_out)
            hidden_states = self._add_residual(residual, self._apply_dropout(mlp_out, "mlp"))
        elif topology == "post_residual":
            residual = hidden_states
            attn_outputs, captured_kv = self._call_attention(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                resolved_freqs,
                alibi=alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            hidden_states = self._add_residual(residual, self._apply_dropout(attn_outputs.attention_output, "attn"))
            if self._apply_mid_sharding:
                hidden_states = self._apply_hidden_sharding(hidden_states)
            if attn_pre_norm is not None:
                hidden_states = attn_pre_norm(hidden_states)
            residual = hidden_states
            mlp_out, router_logits = self._call_mlp(hidden_states)
            hidden_states = self._add_residual(residual, self._apply_dropout(mlp_out, "mlp"))
            if mlp_pre_norm is not None:
                hidden_states = mlp_pre_norm(hidden_states)
        else:  # "pre"
            residual = hidden_states
            attn_in = attn_pre_norm(hidden_states) if attn_pre_norm is not None else hidden_states
            if self._apply_norm_sharding:
                attn_in = self._apply_hidden_sharding(attn_in)
            attn_outputs, captured_kv = self._call_attention(
                attn_in,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                resolved_freqs,
                alibi=alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            hidden_states = self._add_residual(residual, self._apply_dropout(attn_outputs.attention_output, "attn"))
            if self._apply_mid_sharding:
                hidden_states = self._apply_hidden_sharding(hidden_states)
            residual = hidden_states
            mlp_in = mlp_pre_norm(hidden_states) if mlp_pre_norm is not None else hidden_states
            mlp_out, router_logits = self._call_mlp(mlp_in)
            hidden_states = self._add_residual(residual, self._apply_dropout(mlp_out, "mlp"))

        if self._checkpoint_layer_output:
            hidden_states = checkpoint_name(hidden_states, "layer_output")
        if self._apply_output_sharding:
            hidden_states = self._apply_hidden_sharding(hidden_states)

        out_kwargs: dict[str, Any] = {
            "hidden_states": hidden_states,
            "attention_weight": attn_outputs.attention_weight,
            "cache_view": attn_outputs.cache_view,
        }
        if router_logits is not None and (output_router_logits or not self._filter_router_logits_by_flag()):
            out_kwargs["router_logits"] = router_logits

        decoder_out = DecoderLayerOutput(**out_kwargs)
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out

    def _filter_router_logits_by_flag(self) -> bool:
        """When True, only emit ``router_logits`` if ``output_router_logits=True``."""
        return False
