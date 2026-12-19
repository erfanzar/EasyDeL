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

"""Model-step compilation, caching, and execution for eSurge (SPMD and MPMD PP)."""

from __future__ import annotations

import inspect
import typing as tp
from collections import OrderedDict

import jax
import spectrax as spx
from eformer.loggings import get_logger
from jax import numpy as jnp
from jax.experimental.layout import Format, Layout
from jax.sharding import NamedSharding, PartitionSpec

from easydel.caching import (
    HybridCache,
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RaggedPagesMetadata,
    UnifiedAttentionCache,
    UnifiedAttentionCacheConfig,
)
from easydel.infra.sharding import (
    MeshLike,
    decode_mode_specs,
    record_single_token_rows_queries,
    replicate_on_array_mesh,
    resolve_stage_mesh,
    single_token_rows,
)
from easydel.utils import set_inference_mode

from ..execution_types import BackboneOutputs, BatchMetadata, ModelStepOutputs, StepFunctionInputs
from ..pipeline_plan import PipelineInferencePlan
from ..pipeline_runtime import PipelineStageRuntime
from .state_packing import StatePacker

logger = get_logger("eSurge-ModelExecutor")

if tp.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers

_MAX_RELAYOUT_SHARED_BYTES = 256 * 1024**2
DECODE_LAYOUT_MAX_TOKENS_PER_REQ = 4
_RECURRENT_LAYER_TYPES = frozenset(
    {"linear_attention", "kda_linear_attention", "parallel_hybrid", "hybrid", "hybrid_sliding"}
)


def traces_decode_layout(num_tokens: int, padded_num_reqs: int) -> bool:
    """Whether the general SPMD model step of ``(num_tokens, padded_num_reqs)`` traces under decode layout."""
    return int(num_tokens) <= DECODE_LAYOUT_MAX_TOKENS_PER_REQ * int(padded_num_reqs)


def _iter_model_configs(config_or_model: tp.Any) -> list[tp.Any]:
    """Return ``[root_config, *nested_text_configs]`` without duplicates or ``None`` entries."""
    config = getattr(config_or_model, "config", config_or_model)
    if config is None:
        return []
    configs: list[tp.Any] = [config]
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            tc = get_text_config()
        except TypeError:
            tc = get_text_config(True)
        except Exception:
            tc = None
        if tc is not None and tc not in configs:
            configs.append(tc)
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and text_cfg not in configs:
        configs.append(text_cfg)
    return configs


def resolve_serving_vocab_size(config_or_model: tp.Any) -> int:
    """Resolve LM-head output vocabulary width (``total_vocab_size`` > ``unpadded_vocab_size`` > ``vocab_size``)."""
    configs = _iter_model_configs(config_or_model)
    module = config_or_model if hasattr(config_or_model, "config") else None
    root, nested = (configs[0] if configs else None), configs[1:]
    for attr, include_module in (("total_vocab_size", False), ("unpadded_vocab_size", True), ("vocab_size", True)):
        for src in (root, *((module,) if include_module and module is not None else ()), *nested):
            candidate = getattr(src, attr, None)
            if candidate is None:
                continue
            try:
                value = int(candidate)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
    raise AttributeError(
        f"Could not resolve serving vocabulary size from {type(config_or_model).__name__}; "
        "expected one of `total_vocab_size`, `unpadded_vocab_size`, or `vocab_size`."
    )


def resolve_lm_logit_postprocess(model: "EasyDeLBaseModule") -> tp.Callable[[jax.Array], jax.Array] | None:
    """Return the model's authoritative ``get_lm_logit_postprocess()`` callable, or ``None``."""
    hook = getattr(model, "get_lm_logit_postprocess", None)
    return hook() if callable(hook) else None


def resolve_model_logits_dtype(model: "EasyDeLBaseModule") -> jnp.dtype:
    """Infer LM-head output dtype (accounting for post-processing promotion) via zero-compute ``eval_shape``."""
    explicit = getattr(model, "lm_logits_dtype", None)
    if explicit is not None:
        return jnp.dtype(explicit)
    base_dtype = jnp.dtype(getattr(model, "dtype", jnp.bfloat16))
    postprocess = resolve_lm_logit_postprocess(model)
    if postprocess is None:
        return base_dtype
    for shape in ((1, 1), (1,)):
        try:
            inferred = jax.eval_shape(postprocess, jax.ShapeDtypeStruct(shape, base_dtype))
            out_dtype = getattr(inferred, "dtype", None)
            if out_dtype is not None:
                return jnp.dtype(out_dtype)
        except Exception:
            continue
    return base_dtype


def _projection_dim(projection: tp.Any, attr: str, shape_idx: int) -> int | None:
    """Resolve an input/output width from a projection attribute or its 2D weight shape."""
    dim = getattr(projection, attr, None)
    if dim is None:
        shape = getattr(getattr(getattr(projection, "weight", None), "value", None), "shape", ())
        if len(shape) == 2:
            dim = shape[shape_idx]
    return dim


def _vocab_sharded_argmax(logits: jax.Array, jax_mesh: tp.Any, tp_vocab_axis: str) -> jax.Array:
    """Compute global argmax over vocab-sharded logits via one packed uint32 all-gather."""

    def _local(local_logits: jax.Array) -> jax.Array:
        local_v = int(local_logits.shape[-1])
        local_idx = jnp.argmax(local_logits, axis=-1).astype(jnp.int32)
        local_max = jnp.take_along_axis(local_logits, local_idx[:, None], axis=-1)[:, 0].astype(jnp.float32)
        global_idx = local_idx + jax.lax.axis_index(tp_vocab_axis).astype(jnp.int32) * local_v
        packed = jnp.stack([jax.lax.bitcast_convert_type(local_max, jnp.uint32), global_idx.astype(jnp.uint32)], axis=1)
        all_packed = jax.lax.all_gather(packed, tp_vocab_axis, axis=1, tiled=True)
        all_max = jax.lax.bitcast_convert_type(all_packed[:, 0::2], jnp.float32)
        all_idx = all_packed[:, 1::2].astype(jnp.int32)
        return jnp.take_along_axis(all_idx, jnp.argmax(all_max, axis=1)[:, None], axis=1)[:, 0]

    return jax.shard_map(
        _local,
        mesh=jax_mesh,
        in_specs=PartitionSpec(None, tp_vocab_axis),
        out_specs=PartitionSpec(),
        check_vma=False,
    )(logits)


def _project_stage_lm_head(
    lm_head_graphdef: tp.Any,
    head_state: tp.Any,
    hidden: jax.Array,
    *,
    uses_tied_projection: bool,
    postprocess: tp.Callable[[jax.Array], jax.Array] | None,
    scope: str,
    tied_precision: tp.Any = None,
) -> jax.Array:
    """Project hidden rows through the exported stage-local LM head and apply optional post-processing."""
    with jax.named_scope(f"{scope}/project"):
        projection = spx.bind(lm_head_graphdef, head_state)
        if uses_tied_projection:
            attend = getattr(projection, "attend", None)
            if attend is None:
                logits = jnp.dot(hidden, projection.weight.value.T, precision=tied_precision)
            elif "precision" in inspect.signature(attend).parameters:
                logits = attend(hidden, precision=tied_precision)
            else:
                logits = attend(hidden)
        else:
            native_forward = getattr(projection, "native_forward", None)
            logits = projection(hidden) if native_forward is None else native_forward(hidden)
    with jax.named_scope(f"{scope}/logit_postprocess"):
        if postprocess is not None:
            logits = postprocess(logits)
    return logits


class ModelStepExecutor:
    """Compile, cache, and execute SPMD and MPMD pipeline-parallel model steps."""

    supports_cache_groups = True

    def __init__(
        self,
        *,
        model: "EasyDeLBaseModule",
        mesh: MeshLike,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        max_num_reqs: int,
        graphdef: tp.Any,
        empty_sharding: jax.sharding.Sharding,
        use_aot_forward: bool,
        cache_capacity: int = 64,
        mpmd_scheduler: MpMdSchedulers | None = None,
        pipeline_plan: PipelineInferencePlan | None = None,
        full_hidden_state_max_tokens: int = 0,
        return_hidden_states: bool = True,
        enable_spec_recurrent_commit: bool = False,
        input_sharding: jax.sharding.Sharding | None = None,
        slot_indexed_state: bool = False,
        recurrent_slot_group_size: int = 1,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
    ) -> None:
        """Initialize compiled-step builders, leaf packers, caches, and optional PP stage runtime."""
        del cache_capacity
        self.model = model
        self.mesh = mesh
        self.metadata = metadata
        self.max_num_reqs = int(max_num_reqs)
        self.graphdef = graphdef
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        if self.cache_group_configs:
            if not self.layer_to_cache_group or any(
                index < 0 or index >= len(self.cache_group_configs) for index in self.layer_to_cache_group
            ):
                raise ValueError("Grouped cache configs require a valid layer_to_cache_group mapping")
        elif self.layer_to_cache_group:
            raise ValueError("layer_to_cache_group requires cache_group_configs")

        self._metadata_version = metadata.version
        self._use_slot_mapping = self._metadata_version == "v2"
        self._empty_sharding = empty_sharding
        self.use_aot_forward = bool(use_aot_forward)
        self.full_hidden_state_max_tokens = max(0, int(full_hidden_state_max_tokens))
        self.return_hidden_states = bool(return_hidden_states)
        self.mpmd_scheduler = mpmd_scheduler
        self.pipeline_plan = pipeline_plan
        self.enable_spec_recurrent_commit = bool(enable_spec_recurrent_commit)
        self._slot_indexed_state = bool(slot_indexed_state)
        self.recurrent_slot_group_size = max(1, int(recurrent_slot_group_size))
        self.main_hidden_enabled = False
        self._input_sharding = input_sharding if input_sharding is not None else empty_sharding
        self._flat_state_args = not self._uses_mpmd_mesh()
        self._graphstate_treedef = jax.tree_util.tree_structure(graphstate_template)
        self._graphother_treedef = jax.tree_util.tree_structure(graphother_template)
        self._graphstate_packer: StatePacker | None = None
        self._graphother_packer: StatePacker | None = None
        self._packed_source_leaves: tuple[tuple[tp.Any, ...], tuple[tp.Any, ...]] | None = None
        if self._flat_state_args:
            gs_packer = StatePacker(tuple(jax.tree_util.tree_leaves(graphstate_template)))
            go_packer = StatePacker(tuple(jax.tree_util.tree_leaves(graphother_template)))
            self._graphstate_packer = gs_packer if gs_packer.is_effective else None
            self._graphother_packer = go_packer if go_packer.is_effective else None
            if self._graphstate_packer is not None or self._graphother_packer is not None:
                logger.info(
                    "eSurge packed-args: graphstate %d->%d leaves, graphother %d->%d leaves (%.1f MB packed copies)",
                    gs_packer.num_leaves,
                    gs_packer.packed_arg_count if gs_packer.is_effective else gs_packer.num_leaves,
                    go_packer.num_leaves,
                    go_packer.packed_arg_count if go_packer.is_effective else go_packer.num_leaves,
                    (
                        (gs_packer.packed_bytes if gs_packer.is_effective else 0)
                        + (go_packer.packed_bytes if go_packer.is_effective else 0)
                    )
                    / 1024**2,
                )

        self._runtime_graphstate_arg: tp.Any = graphstate_template
        self._runtime_graphother_arg: tp.Any = graphother_template
        self._graph_arg_formats: tuple[tuple[tp.Any, ...], tuple[tp.Any, ...]] | None = None
        self._graph_arg_formats_resolved = False
        self.set_runtime_graph_args(graphstate_template, graphother_template)
        self._pipeline_runtime = (
            PipelineStageRuntime(plan=pipeline_plan) if pipeline_plan is not None and pipeline_plan.is_enabled else None
        )
        self._lm_head_uses_tied_projection = self._uses_tied_lm_head() if self._uses_mpmd_mesh() else False
        self._lm_head_hidden_sharding_cache: dict[tuple[int, ...], NamedSharding | None] = {}

        step_templates = dict(
            kv_pages_template=kv_pages_template,
            graphstate_template=graphstate_template,
            graphother_template=graphother_template,
        )
        # Disjoint jit instances keep standard and decode-layout trace caches separate.
        self._backbone_fn, self._backbone_fn_decode = (self._build_backbone_fn(**step_templates) for _ in range(2))
        self._model_step_fn, self._model_step_fn_decode = (
            (None, None)
            if self._uses_mpmd_mesh()
            else tuple(self._build_model_step_fn(**step_templates) for _ in range(2))
        )
        self._can_fuse_pipeline_model_step = (
            self._uses_mpmd_mesh()
            and not self._lm_head_uses_tied_projection
            and not self._model_uses_hybrid_linear_attention()
        )
        self._pipeline_model_step_templates: tuple[tp.Any, tp.Any, tp.Any] = tuple(
            self._resolve_sharding_structure(t) for t in (kv_pages_template, graphstate_template, graphother_template)
        )
        self._weight_generation: int = 0
        self._lm_head_fn = self._build_lm_head_fn(
            graphstate_template=graphstate_template, graphother_template=graphother_template
        )
        self._backbone_cache: OrderedDict[tuple[int, str, str, bool], tp.Any] = OrderedDict()
        self._lm_head_cache: OrderedDict[tuple[int, str, str], tp.Any] = OrderedDict()
        self._pipeline_model_step_fn_cache: OrderedDict[tuple[int, str], tp.Any] = OrderedDict()
        self._pipeline_lm_head_cache: OrderedDict[tuple[int, tuple[int, ...], tuple[int, ...], str, str], tp.Any] = (
            OrderedDict()
        )
        self._cache: OrderedDict[tuple[int, int, str, str], tp.Any] = OrderedDict()
        self._single_token_pairs: set[tuple[int, int]] = set()
        self._pipeline_kv_carry_map_cache: dict[tuple[int, tuple[tp.Hashable, ...]], dict[int, dict[int, int]]] = {}
        self._lm_head_graphdef: tp.Any | None = None
        self._lm_head_state: tp.Any | None = None
        self._lm_head_postprocess: tp.Callable[[jax.Array], jax.Array] | None = None
        if self._uses_mpmd_mesh():
            self.refresh_lm_head_state(graphdef=graphdef, graphstate=graphstate_template, graphother=graphother_template)

    def set_runtime_graph_args(self, graphstate: tp.Any, graphother: tp.Any) -> None:
        """Cache hot-path graph-state call arguments (flattened/packed on SPMD, nested on MPMD)."""
        if not self._flat_state_args:
            self._runtime_graphstate_arg = graphstate
            self._runtime_graphother_arg = graphother
            return
        gs_leaves, gs_treedef = jax.tree_util.tree_flatten(graphstate)
        go_leaves, go_treedef = jax.tree_util.tree_flatten(graphother)
        if gs_treedef != self._graphstate_treedef or go_treedef != self._graphother_treedef:
            raise ValueError(
                "set_runtime_graph_args received graph pytrees whose treedef does not match the "
                "templates this executor's StatePacker was built from "
                f"(graphstate match={gs_treedef == self._graphstate_treedef}, "
                f"graphother match={go_treedef == self._graphother_treedef}). "
                "Rebuild the executor when the model graph structure changes."
            )
        gs_leaves, go_leaves = tuple(gs_leaves), tuple(go_leaves)
        gs_arg = self._graphstate_packer.pack(gs_leaves) if self._graphstate_packer is not None else gs_leaves
        go_arg = self._graphother_packer.pack(go_leaves) if self._graphother_packer is not None else go_leaves
        self._runtime_graphstate_arg, self._runtime_graphother_arg = self._apply_graph_arg_formats(gs_arg, go_arg)
        self._packed_source_leaves = (gs_leaves, go_leaves)

    def runtime_graph_args(self) -> tuple[tp.Any, tp.Any]:
        """Return cached graph-state arguments for hot-path dispatch."""
        return self._runtime_graphstate_arg, self._runtime_graphother_arg

    def _graph_call_args(self, graphstate: tp.Any, graphother: tp.Any) -> tuple[tp.Any, tp.Any]:
        """Convert graph pytrees into compiled-call form, reusing cached packed buffers when leaf-identical."""
        if not self._flat_state_args:
            return graphstate, graphother
        gs_leaves = tuple(jax.tree_util.tree_leaves(graphstate))
        go_leaves = tuple(jax.tree_util.tree_leaves(graphother))
        if self._packed_source_leaves is not None:
            cached_gs, cached_go = self._packed_source_leaves
            if (
                len(gs_leaves) == len(cached_gs)
                and len(go_leaves) == len(cached_go)
                and all(a is b for a, b in zip(gs_leaves, cached_gs, strict=True))
                and all(a is b for a, b in zip(go_leaves, cached_go, strict=True))
            ):
                return self._runtime_graphstate_arg, self._runtime_graphother_arg
        gs_arg = self._graphstate_packer.pack(gs_leaves) if self._graphstate_packer is not None else gs_leaves
        go_arg = self._graphother_packer.pack(go_leaves) if self._graphother_packer is not None else go_leaves
        return self._apply_graph_arg_formats(gs_arg, go_arg)

    def _apply_graph_arg_formats(self, gs_arg: tp.Any, go_arg: tp.Any) -> tuple[tp.Any, tp.Any]:
        """Place flat graph arguments into any adopted decode-program physical layouts."""
        if self._graph_arg_formats is None:
            return gs_arg, go_arg
        placed = []
        for arg, formats in zip((gs_arg, go_arg), self._graph_arg_formats, strict=True):
            leaves = list(arg)
            for idx, fmt in enumerate(formats):
                if fmt is not None:
                    current = getattr(leaves[idx], "format", None)
                    if current is None or current.layout != fmt.layout:
                        leaves[idx] = jax.device_put(leaves[idx], fmt)
            placed.append(tuple(leaves))
        return placed[0], placed[1]

    def _adopt_decode_graph_layouts(
        self,
        auto_fn: tp.Callable[..., tp.Any],
        lower_args: tuple[tp.Any, ...],
    ) -> tp.Any | None:
        """Compile the first decode step with ``Layout.AUTO`` graph inputs and adopt integer-leaf layouts."""
        graphdef, gs_arg, go_arg, *rest = lower_args
        _abstract = lambda arg: jax.ShapeDtypeStruct(arg.shape, arg.dtype, sharding=arg.sharding)  # noqa: E731
        compiled = auto_fn.lower(  # pyright: ignore[reportFunctionMemberAccess]
            graphdef, tuple(map(_abstract, gs_arg)), tuple(map(_abstract, go_arg)), *rest
        ).compile()
        arg_formats = compiled.input_formats[0]
        if len(arg_formats) < 2 or len(arg_formats[0]) != len(gs_arg) or len(arg_formats[1]) != len(go_arg):
            return None

        budget, all_adopted, over_budget, adopted_bytes, num_adopted = _MAX_RELAYOUT_SHARED_BYTES, True, 0, 0, 0
        formats_out = []
        for arg, formats, packer in (
            (gs_arg, arg_formats[0], self._graphstate_packer),
            (go_arg, arg_formats[1], self._graphother_packer),
        ):
            owned = len(packer.groups) if packer is not None else 0
            targets: list[tp.Any] = []
            for idx, (leaf, fmt) in enumerate(zip(arg, formats, strict=True)):
                current, layout = getattr(leaf, "format", None), getattr(fmt, "layout", None)
                if (
                    not isinstance(layout, Layout)
                    or current is None
                    or current.layout == layout
                    or not jnp.issubdtype(leaf.dtype, jnp.integer)
                ):
                    if isinstance(layout, Layout) and current is not None and current.layout != layout:
                        all_adopted = False
                    targets.append(None)
                    continue
                cost = 0 if idx < owned else int(leaf.addressable_shards[0].data.nbytes)
                if cost > budget:
                    all_adopted = False
                    over_budget += 1
                    targets.append(None)
                    continue
                budget -= cost
                adopted_bytes += cost
                num_adopted += 1
                targets.append(Format(layout, leaf.sharding))
            formats_out.append(tuple(targets))

        self._graph_arg_formats = (formats_out[0], formats_out[1])
        if num_adopted:
            self._runtime_graphstate_arg, self._runtime_graphother_arg = self._apply_graph_arg_formats(
                self._runtime_graphstate_arg, self._runtime_graphother_arg
            )
        logger.info(
            "eSurge graph-argument layouts: %d integer leaves re-laid out for the decode program (%.1f MB/device of "
            "copies shared with the model state; %d over budget)",
            num_adopted,
            adopted_bytes / 1024**2,
            over_budget,
        )
        return compiled if all_adopted else None

    def _uses_spmd_dp(self) -> bool:
        """Whether compiled model inputs use rank-major DP layout."""
        return int(getattr(self.metadata, "data_parallel_size", 1)) > 1

    def _as_model_batch(self, flat: jax.Array) -> jax.Array:
        """View a flat token buffer as ``[1, T, ...]`` or ``[dp, T / dp, ...]``."""
        if not self._uses_spmd_dp():
            return jnp.expand_dims(flat, 0)
        dp_size = int(getattr(self.metadata, "data_parallel_size", 1))
        return flat.reshape((dp_size, int(flat.shape[0]) // dp_size, *flat.shape[1:]))

    def _model_side_inputs(self, metadata: BatchMetadata) -> dict[str, tp.Any]:
        """Batch model-declared per-token side inputs identically to token IDs."""
        side = metadata.model_side_inputs
        return {name: self._as_model_batch(value) for name, value in side.items()} if side else {}

    def _flatten_model_hidden(self, hidden_states: jax.Array) -> jax.Array:
        """Flatten model hidden states back to token-major rows ``[T, hidden]``."""
        return hidden_states.reshape((-1, hidden_states.shape[-1])) if self._uses_spmd_dp() else hidden_states.squeeze(0)

    @property
    def _plain_recurrent_slots(self) -> bool:
        """Whether non-DP steps pass per-row pooled recurrent slots into ``cache_metadata``."""
        return bool(getattr(self, "_slot_indexed_state", False))

    def _build_cache_metadata(self, metadata: BatchMetadata, num_reqs_max_model_len: int) -> RaggedPagesMetadata:
        """Construct per-step :class:`RaggedPagesMetadata` from packed :class:`BatchMetadata`."""
        use_spmd_dp = self._uses_spmd_dp()
        spec_recurrent_commit = metadata.spec_recurrent_commit
        group = int(getattr(self, "recurrent_slot_group_size", 1) or 1)
        read_offset = commit_lens = None
        if group > 1 and spec_recurrent_commit is not None and not use_spmd_dp:
            rows = num_reqs_max_model_len
            qsl = metadata.query_start_loc[: rows + 1]
            before = metadata.seq_lens[:rows] - (qsl[1:] - qsl[:-1])
            base = spec_recurrent_commit[0, :rows]
            read_offset = jnp.where(before > 0, jnp.clip(before - base, 0, group - 1), 0).astype(jnp.int32)
            commit_lens = jnp.ones((rows,), jnp.int32)
            spec_recurrent_commit = None
        return RaggedPagesMetadata(
            pages_tables=metadata.pages_tables,
            context_lens=(
                metadata.rank_context_lens[:num_reqs_max_model_len]
                if use_spmd_dp
                else metadata.seq_lens[:num_reqs_max_model_len]
            ),
            query_start_loc=(
                metadata.rank_query_start_loc if use_spmd_dp else metadata.query_start_loc[: num_reqs_max_model_len + 1]
            ),
            num_seqs=jnp.array([metadata.num_requests], dtype=jnp.int32),
            num_slices_per_kv_cache_update_page=self.metadata.num_slices_per_kv_cache_update_page,
            page_size=self.metadata.page_size,
            request_distribution=metadata.rank_request_distribution,
            slot_mapping=metadata.slot_mapping,
            num_kv_update_slices=metadata.num_kv_update_slices,
            spec_recurrent_commit=spec_recurrent_commit,
            recurrent_state_indices=(
                metadata.rank_recurrent_state_indices if (use_spmd_dp or self._plain_recurrent_slots) else None
            ),
            recurrent_read_offset=read_offset,
            recurrent_commit_lens=commit_lens,
            recurrent_slot_group_size=group if read_offset is not None else 1,
            version=self._metadata_version,
            cache_groups=metadata.cache_groups,
            layer_to_cache_group=metadata.layer_to_cache_group,
        )

    def _prepare_model_call(
        self,
        model: "EasyDeLBaseModule",
        metadata: BatchMetadata,
        *,
        scope: str,
    ) -> tuple[dict[str, tp.Any], jax.Array, dict[str, tp.Any]]:
        """Assemble ``(model_inputs, position_ids, external_inputs)`` for a compiled forward pass."""
        external_inputs: dict[str, tp.Any] = self._model_side_inputs(metadata)
        if metadata.pixel_values is not None or metadata.pixel_values_videos is not None:
            external_inputs.update(
                pixel_values=metadata.pixel_values,
                image_grid_thw=metadata.image_grid_thw,
                pixel_values_videos=metadata.pixel_values_videos,
                video_grid_thw=metadata.video_grid_thw,
            )
        if metadata.deepstack_visual_embeds is not None:
            if metadata.visual_pos_masks is None:
                raise ValueError("`visual_pos_masks` must be provided when `deepstack_visual_embeds` is set.")
            external_inputs.update(
                visual_pos_masks=self._as_model_batch(metadata.visual_pos_masks),
                deepstack_visual_embeds=list(metadata.deepstack_visual_embeds),
            )

        input_ids_view = metadata.model_input_ids
        if metadata.mrope_position_ids is not None:
            positions = metadata.mrope_position_ids
            dp_size = int(getattr(self.metadata, "data_parallel_size", 1))
            position_ids = positions.reshape((positions.shape[0], dp_size, positions.shape[1] // dp_size))
        else:
            position_ids = self._as_model_batch(metadata.position_ids_buf)

        with jax.named_scope(f"{scope}/prepare_inputs"):
            if metadata.prefill_embeds is not None and metadata.prefill_embeds_mask is not None:
                batched_input_ids = self._as_model_batch(input_ids_view)
                base_embeds = model.compute_embedding(batched_input_ids)
                override = self._as_model_batch(metadata.prefill_embeds).astype(base_embeds.dtype)
                mask = self._as_model_batch(metadata.prefill_embeds_mask)[..., None]
                model_inputs: dict[str, tp.Any] = {
                    "input_ids": None,
                    "inputs_embeds": jnp.where(mask, override, base_embeds),
                }
                token_id_kwarg = getattr(model, "_esurge_prefill_embeds_token_id_kwarg", None)
                if token_id_kwarg and token_id_kwarg not in external_inputs:
                    external_inputs[token_id_kwarg] = batched_input_ids
            else:
                model_inputs = {"input_ids": self._as_model_batch(input_ids_view)}
        return model_inputs, position_ids, external_inputs

    def _unpack_and_bind(self, graphdef: tp.Any, graphstate: tp.Any, graphother: tp.Any) -> "EasyDeLBaseModule":
        """Unpack/unflatten SPMD flat state args if enabled and bind ``graphdef`` to merged state."""
        if self._flat_state_args:
            if self._graphstate_packer is not None:
                graphstate = self._graphstate_packer.unpack(graphstate)
            if self._graphother_packer is not None:
                graphother = self._graphother_packer.unpack(graphother)
            graphstate = jax.tree_util.tree_unflatten(self._graphstate_treedef, graphstate)
            graphother = jax.tree_util.tree_unflatten(self._graphother_treedef, graphother)
        return spx.bind(graphdef, graphstate.merge(graphother, copy=False))

    def _run_model_backbone(
        self,
        model: "EasyDeLBaseModule",
        kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        metadata: BatchMetadata,
        *,
        num_reqs_max_model_len: int,
        scope: str,
        extra_external: dict[str, tp.Any] | None = None,
    ) -> tp.Any:
        """Build cache/call inputs and run the transformer backbone with ``apply_lm_head=False``."""
        with jax.named_scope(f"{scope}/cache_metadata"):
            cache_metadata = self._build_cache_metadata(metadata, num_reqs_max_model_len)
        model_inputs, position_ids, external_inputs = self._prepare_model_call(model, metadata, scope=scope)
        if extra_external:
            external_inputs.update(extra_external)
        with jax.named_scope(f"{scope}/model_forward"):
            with set_inference_mode():
                return model(
                    **model_inputs,
                    position_ids=position_ids,
                    past_key_values=kv_pages,
                    cache_metadata=cache_metadata,
                    apply_lm_head=False,
                    **external_inputs,
                )

    def clear_runtime_graph_args(self) -> None:
        """Drop cached graph arguments, exported LM-head state, and PP prepare cache."""
        self._runtime_graphstate_arg = None
        self._runtime_graphother_arg = None
        self._packed_source_leaves = None
        self._lm_head_state = None
        self._lm_head_graphdef = None
        self._lm_head_postprocess = None
        pipeline_runtime = getattr(self, "_pipeline_runtime", None)
        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
            pipeline_runtime.clear_prepare_cache()

    def _graph_arg_sharding(self, state: tp.Any, packer: StatePacker | None = None) -> tp.Any:
        """Resolve ``in_shardings`` for a graph-state arg (packed flat tuple on SPMD, nested on MPMD)."""
        sharding = spx.extract_sharding_structure(state, mesh=self.mesh)
        if not self._flat_state_args:
            return sharding
        state_leaves = tuple(jax.tree_util.tree_leaves(state))
        sharding_leaves = tuple(jax.tree_util.tree_leaves(sharding))
        if len(sharding_leaves) != len(state_leaves):
            return None
        return packer.packed_shardings(sharding_leaves) if packer is not None else sharding_leaves

    @property
    def pipeline_runtime(self) -> PipelineStageRuntime | None:
        """Resident SpectraX PP runtime for MPMD execution, or ``None``."""
        return self._pipeline_runtime

    @property
    def supports_pipeline_model_step(self) -> bool:
        """Whether this MPMD executor supports the fused backbone + LM-head PP step."""
        return self._can_fuse_pipeline_model_step

    def clear_cache(self) -> None:
        """Clear all compiled executable, carry-map, sharding, and PP prepare caches."""
        for cache in (
            self._backbone_cache,
            self._lm_head_cache,
            self._pipeline_model_step_fn_cache,
            self._pipeline_lm_head_cache,
            self._cache,
            self._pipeline_kv_carry_map_cache,
            self._lm_head_hidden_sharding_cache,
        ):
            cache.clear()
        if self._pipeline_runtime is not None:
            self._pipeline_runtime.clear_prepare_cache()

    @staticmethod
    def _is_sharding_structure(tree: tp.Any) -> bool:
        """Whether every non-``None`` leaf of ``tree`` is already a ``jax.sharding.Sharding``."""
        return all(isinstance(leaf, jax.sharding.Sharding) for leaf in jax.tree_util.tree_leaves(tree))

    def _resolve_sharding_structure(self, tree_or_sharding: tp.Any) -> tp.Any:
        """Extract a sharding-only pytree without retaining live array references."""
        if tree_or_sharding is None:
            return None
        if self._is_sharding_structure(tree_or_sharding):
            return tree_or_sharding
        return spx.extract_sharding_structure(tree_or_sharding, mesh=self.mesh)

    def on_graphs_updated(self, graphdef_changed: bool = False) -> None:
        """Bump weight generation and invalidate MPMD prepare/compiled caches on weight or graph updates."""
        self._weight_generation = int(getattr(self, "_weight_generation", 0)) + 1
        pipeline_runtime = getattr(self, "_pipeline_runtime", None)
        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
            pipeline_runtime.clear_prepare_cache()
        if graphdef_changed:
            for attr in ("_pipeline_model_step_fn_cache", "_pipeline_kv_carry_map_cache"):
                cache = getattr(self, attr, None)
                if cache is not None:
                    cache.clear()
            cache = getattr(self, "_cache", None)
            if cache is not None:
                for key in [k for k in cache if len(k) >= 4 and k[3] == "mpmd"]:
                    cache.pop(key, None)

    def refresh_kv_pages_template(
        self,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache | None,
    ) -> None:
        """Refresh the KV sharding template without retaining live KV arrays."""
        _, gs_t, go_t = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        self._pipeline_model_step_templates = (self._resolve_sharding_structure(kv_pages_template), gs_t, go_t)

    def refresh_graph_templates(self, graphstate_template: tp.Any = None, graphother_template: tp.Any = None) -> None:
        """Refresh graphstate/graphother sharding templates without retaining live arrays."""
        kv_t, old_gs, old_go = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        self._pipeline_model_step_templates = (
            kv_t,
            old_gs if graphstate_template is None else self._resolve_sharding_structure(graphstate_template),
            old_go if graphother_template is None else self._resolve_sharding_structure(graphother_template),
        )

    def clear_pipeline_templates(self) -> None:
        """Clear stored PP sharding templates."""
        self._pipeline_model_step_templates = (None, None, None)

    def shutdown(self) -> None:
        """Shut down resident PP-stage worker threads if active."""
        if self._pipeline_runtime is not None:
            self._pipeline_runtime.shutdown()

    @staticmethod
    def _cache_store(cache: OrderedDict, key, value) -> None:
        """Insert ``value`` at ``key`` and mark it most-recent."""
        cache[key] = value
        cache.move_to_end(key)

    @staticmethod
    def _cache_lookup(cache: OrderedDict, key):
        """Return ``cache[key]`` and mark it most-recent."""
        value = cache[key]
        cache.move_to_end(key)
        return value

    @staticmethod
    def _kv_prepare_signature(kv_pages: tp.Any, metadata: tp.Any) -> tuple[tp.Hashable, ...]:
        """Static KV shape/metadata signature for SpectraX PP prepare-cache keys."""
        leaves = jax.tree_util.tree_leaves(kv_pages)
        leaf_sigs = {
            (tuple(int(d) for d in getattr(leaf, "shape", ())), str(getattr(leaf, "dtype", type(leaf).__name__)))
            for leaf in leaves
            if hasattr(leaf, "shape")
        }
        return (
            type(kv_pages).__name__,
            type(metadata).__name__,
            str(getattr(metadata, "version", "")),
            int(getattr(metadata, "num_pages", -1) or -1),
            int(getattr(metadata, "page_size", -1) or -1),
            int(getattr(metadata, "max_num_pages_per_req", -1) or -1),
            len(leaves),
            tuple(sorted(leaf_sigs)),
        )

    def _metadata_sharding_template(self) -> BatchMetadata:
        """Build the :class:`BatchMetadata` ``in_shardings`` template for compiled steps."""
        use_dp = self._uses_spmd_dp()
        rep = self._empty_sharding
        inp = self._input_sharding if use_dp else rep
        rec = rep if (use_dp or self._plain_recurrent_slots) else None
        spec = rep if self.enable_spec_recurrent_commit else None
        return BatchMetadata(
            packed_qsl_seqlens=rep,
            packed_i32_padded=rep,
            packed_f32_padded=rep,
            packed_misc_i32=rep,
            pages_tables=rep,
            input_ids_buf=inp,
            position_ids_buf=inp,
            dp_query_start_loc=rep if use_dp else None,
            dp_request_distribution=rep if use_dp else None,
            dp_context_lens=rep if use_dp else None,
            dp_recurrent_state_indices=rec,
            input_token_handoff_positions=rep,
            input_token_handoff_ids=rep,
            input_token_handoff_count=rep,
            input_token_handoff_offset=rep,
            slot_mapping=rep if self._use_slot_mapping else None,
            num_kv_update_slices=rep if self._use_slot_mapping else None,
            spec_recurrent_commit=spec,
            cache_groups=tuple(
                RaggedPagesMetadata(
                    pages_tables=rep,
                    context_lens=rep,
                    query_start_loc=rep,
                    num_seqs=rep,
                    slot_mapping=rep if config.version == "v2" else None,
                    position_ids=inp,
                    request_distribution=rep,
                    num_kv_update_slices=rep if config.version == "v2" else None,
                    spec_recurrent_commit=spec,
                    recurrent_state_indices=rec,
                    version=config.version,
                    num_slices_per_kv_cache_update_page=config.num_slices_per_kv_cache_update_page,
                    page_size=config.page_size,
                )
                for config in getattr(self, "cache_group_configs", ())
            ),
            layer_to_cache_group=getattr(self, "layer_to_cache_group", ()),
        )

    def _uses_mpmd_mesh(self) -> bool:
        """Whether the active mesh requires MPMD compilation and dispatch."""
        return self.mesh.is_mpmd

    def _stage_mesh_for_rank(self, *, is_final: bool):
        """Resolve either the final-layer stage mesh or stage-0 embedding mesh (``None`` on SPMD)."""
        if not self._uses_mpmd_mesh():
            return None
        if self.pipeline_plan is not None and self.pipeline_plan.is_enabled and self.pipeline_plan.stage_meshes:
            return self.pipeline_plan.stage_meshes[int(self.pipeline_plan.final_stage) if is_final else 0]
        mpmd_dim = int(getattr(self.mesh, "mpmd_dim", 1))
        if not is_final:
            return resolve_stage_mesh(self.mesh, stage=(0, mpmd_dim))
        total_layers = int(getattr(self.model.config.get_text_config(), "num_hidden_layers", 1))
        stage = (
            self.model._layer_physical_stage_assignment(total_layers - 1, total_layers)
            if hasattr(self.model, "_layer_physical_stage_assignment")
            else (mpmd_dim - 1, mpmd_dim)
        )
        return resolve_stage_mesh(self.mesh, stage=stage)

    def _final_stage_mesh(self):
        """Resolve the submesh owning the final transformer layer, or ``None`` on SPMD."""
        return self._stage_mesh_for_rank(is_final=True)

    def _embedding_stage_mesh(self):
        """Resolve the submesh owning the input embedding layer (stage 0), or ``None`` on SPMD."""
        return self._stage_mesh_for_rank(is_final=False)

    def _lm_head_stage_mesh(self):
        """Return the embedding-stage mesh for tied LM heads, else the final-stage mesh."""
        return self._embedding_stage_mesh() if self._lm_head_uses_tied_projection else self._final_stage_mesh()

    def _lm_head_replicated_sharding(self) -> NamedSharding | None:
        """Fully replicated ``NamedSharding`` over the LM-head stage, or ``None``."""
        stage_mesh = self._lm_head_stage_mesh()
        return None if stage_mesh is None else NamedSharding(stage_mesh, PartitionSpec())

    def _uses_tied_lm_head(self, model: "EasyDeLBaseModule | None" = None) -> bool:
        """Resolve whether split LM heads must export the input embedding projection."""
        model = self.model if model is None else model
        resolver = getattr(model, "_tie_embeddings_enabled", None)
        if callable(resolver):
            return bool(resolver())
        for config in _iter_model_configs(model):
            for key in ("tie_word_embeddings", "share_input_output_layers"):
                if hasattr(config, key) and bool(getattr(config, key)):
                    return True
        return False

    def _lm_head_input_dim(self) -> int:
        """Resolve the hidden width expected by the selected vocabulary projection."""
        tied = self._uses_tied_lm_head()
        getter = getattr(self.model, "get_embedding" if tied else "get_lm_head", None)
        projection = getter() if callable(getter) else None
        width = _projection_dim(projection, "features" if tied else "in_features", -1 if tied else 0)
        return int(self.model.config.get_text_config().hidden_size if width is None else width)

    def _model_uses_hybrid_linear_attention(self) -> bool:
        """Whether the model config advertises any recurrent/linear-attention layer types."""
        for cfg in _iter_model_configs(self.model):
            layer_types = getattr(cfg, "effective_layer_types", None)
            if layer_types is None:
                layer_types = getattr(cfg, "layer_types", None)
            if layer_types is not None and any(str(t).lower() in _RECURRENT_LAYER_TYPES for t in layer_types):
                return True
        return False

    def _lm_head_hidden_sharding(self, shape: tuple[int, ...]) -> NamedSharding | None:
        """Resolve and cache ``[EMPTY, EMBED]`` decode sharding on the LM-head stage mesh."""
        shape = tuple(int(dim) for dim in shape)
        if shape in self._lm_head_hidden_sharding_cache:
            return self._lm_head_hidden_sharding_cache[shape]
        stage_mesh = self._lm_head_stage_mesh()
        if stage_mesh is None:
            self._lm_head_hidden_sharding_cache[shape] = None
            return None
        resolver = self.model.config.runtime_sharding_resolver.with_mesh(stage_mesh)
        spec = resolver.resolve(
            axes=[spx.common_types.EMPTY, spx.common_types.EMBED],
            mode=spx.common_types.MODE_DECODE,
            shape=shape,
        )
        sharding = NamedSharding(stage_mesh, spec)
        self._lm_head_hidden_sharding_cache[shape] = sharding
        return sharding

    def _place_if_needed(self, array: jax.Array, sharding: NamedSharding | None) -> jax.Array:
        """Place ``array`` onto ``sharding`` unless already matching on mesh and spec."""
        if not self._uses_mpmd_mesh() or sharding is None:
            return array
        current = getattr(array, "sharding", None)
        if (
            isinstance(current, NamedSharding)
            and getattr(current, "mesh", None) == sharding.mesh
            and getattr(current, "spec", None) == sharding.spec
        ):
            return array
        return jax.device_put(array, sharding)

    def _place_lm_head_hidden(self, hidden_states: jax.Array) -> jax.Array:
        """Move ``hidden_states`` onto the LM-head hidden sharding when needed."""
        return self._place_if_needed(hidden_states, self._lm_head_hidden_sharding(tuple(hidden_states.shape)))

    def _place_lm_head_index(self, index: jax.Array) -> jax.Array:
        """Move a PP gather-index tensor onto the LM-head stage replicated sharding when needed."""
        return self._place_if_needed(index, self._lm_head_replicated_sharding())

    def _stage_local_lm_head_state(self, state: tp.Any) -> tp.Any:
        """Pin exported LM-head state leaves onto the LM-head stage submesh."""
        if not self._uses_mpmd_mesh():
            return state
        stage_mesh = self._lm_head_stage_mesh()
        if stage_mesh is None:
            return state
        shardings = spx.extract_sharding_structure(state, mesh=self.mesh, stage_mesh=stage_mesh)
        return jax.tree_util.tree_map(
            lambda x, s: jax.device_put(x, s) if s is not None and hasattr(x, "dtype") else x,
            state,
            shardings,
        )

    def _stage_lm_head_runtime_spec(self) -> tuple[tp.Any, tp.Any, NamedSharding | None, bool, tp.Any]:
        """Validate exported LM-head state and return ``(stage_mesh, mesh_ctx, logits_sharding, tied, precision)``."""
        if self._lm_head_graphdef is None or self._lm_head_state is None:
            raise ValueError("eSurge PP lm_head state was not initialized.")
        stage_mesh = self._lm_head_stage_mesh()
        mesh_context = stage_mesh if stage_mesh is not None else self.model.mesh
        logits_sharding = self._lm_head_replicated_sharding()
        uses_tied = self._lm_head_uses_tied_projection and not getattr(self, "_lm_head_projection_is_complete", False)
        tied_precision = getattr(self, "_lm_head_tied_precision", None)
        return stage_mesh, mesh_context, logits_sharding, uses_tied, tied_precision

    def _refresh_lm_head_postprocess(self, model: "EasyDeLBaseModule") -> None:
        """Capture the live model's final logit post-processing into an identity-hashable token."""
        postprocess = resolve_lm_logit_postprocess(model)
        self._lm_head_postprocess = None if postprocess is None else (lambda logits: postprocess(logits))

    def refresh_lm_head_state(self, *, graphdef: tp.Any, graphstate: tp.Any, graphother: tp.Any) -> None:
        """Re-export the stage-local LM head projection and pin its state to the head stage."""
        if not self._uses_mpmd_mesh():
            return
        with self.model.mesh:
            model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))
        uses_tied_projection = self._uses_tied_lm_head(model)
        projection_factory = getattr(model, "get_lm_head_projection", None)
        projection_is_complete = callable(projection_factory)
        if uses_tied_projection != self._lm_head_uses_tied_projection or projection_is_complete != getattr(
            self, "_lm_head_projection_is_complete", False
        ):
            self.clear_cache()
            self._can_fuse_pipeline_model_step = (
                not uses_tied_projection and not self._model_uses_hybrid_linear_attention()
            )
        self._lm_head_uses_tied_projection = uses_tied_projection
        self._lm_head_projection_is_complete = projection_is_complete
        tied_precision = (
            self._resolve_tied_lm_head_precision(model) if uses_tied_projection and not projection_is_complete else None
        )
        if tied_precision != getattr(self, "_lm_head_tied_precision", None):
            for cache_name in ("_lm_head_cache", "_pipeline_lm_head_cache"):
                cache = getattr(self, cache_name, None)
                if cache is not None:
                    cache.clear()
        self._lm_head_tied_precision = tied_precision
        stage_mesh = self._lm_head_stage_mesh()
        with stage_mesh if stage_mesh is not None else self.model.mesh:
            if projection_is_complete:
                projection = projection_factory()
                self._lm_head_postprocess = None
            else:
                self._refresh_lm_head_postprocess(model)
                projection = model.get_embedding() if self._lm_head_uses_tied_projection else model.get_lm_head()
                text_config = getattr(model.config, "get_text_config", lambda: model.config)()
                total_vocab = getattr(text_config, "total_vocab_size", None)
                unpadded_vocab = None if uses_tied_projection else getattr(text_config, "unpadded_vocab_size", None)
                expected_vocab = total_vocab if total_vocab is not None else unpadded_vocab
                if expected_vocab is not None:
                    projection_vocab = _projection_dim(
                        projection,
                        "num_embeddings" if uses_tied_projection else "out_features",
                        0 if uses_tied_projection else -1,
                    )
                    if projection_vocab != expected_vocab:
                        self.clear_cache()
                        self._lm_head_graphdef = self._lm_head_state = self._lm_head_postprocess = None
                        vocab_kind = "joint-vocabulary" if total_vocab is not None else "unpadded-vocabulary"
                        raise ValueError(
                            f"{type(model).__name__} declares {expected_vocab} {vocab_kind} logits, "
                            f"but its selected split projection exposes {projection_vocab}. "
                            "Implement get_lm_head_projection() with the complete hidden-to-logits map; "
                            "exporting only the text projection would silently discard vocabulary logits."
                        )
            lm_head_graphdef, lm_head_state = spx.export(projection)
        self._lm_head_graphdef = lm_head_graphdef
        self._lm_head_state = self._stage_local_lm_head_state(lm_head_state)

    @staticmethod
    def _resolve_tied_lm_head_precision(model: "EasyDeLBaseModule") -> tp.Any:
        """Return matmul precision of the tied LM head (falling back to model precision)."""
        head = None
        get_head = getattr(model, "get_lm_head", None)
        if callable(get_head):
            try:
                head = get_head()
            except (AttributeError, NotImplementedError):
                head = None
        precision = getattr(head, "precision", None)
        return getattr(model, "precision", None) if precision is None else precision

    def _compile_mode(self) -> str:
        """Return the active compile-mode key suffix (``"mpmd"``, ``"aot"``, or ``"jit"``)."""
        if self._uses_mpmd_mesh():
            return "mpmd"
        return "aot" if self.use_aot_forward else "jit"

    def _cache_put(self, key: tuple[int, int, str, str], value: tp.Any) -> None:
        """Store a compiled fused-step variant in ``self._cache``."""
        self._cache_store(self._cache, key, value)

    def cache_keys(self) -> list:
        """Return all keys across ``_cache``, ``_backbone_cache``, and ``_lm_head_cache``."""
        return list(self._cache.keys()) + list(self._backbone_cache.keys()) + list(self._lm_head_cache.keys())

    def has(self, key: tuple[int, int, str, str]) -> bool:
        """Whether the fused step (SPMD) or both backbone and LM head (MPMD) are compiled for ``key``."""
        mode = key[3] if len(key) == 4 else self._compile_mode()
        if not self._uses_mpmd_mesh():
            return (int(key[0]), int(key[1]), "model_step", mode) in self._cache
        return (
            (key[0], "backbone", mode, True) in self._backbone_cache
            or (key[0], "backbone", mode, False) in self._backbone_cache
        ) and (key[1], "lm_head", mode) in self._lm_head_cache

    def has_model_step(self, num_tokens: int, padded_num_reqs: int) -> bool:
        """Whether the fused model-step variant is compiled."""
        return (int(num_tokens), int(padded_num_reqs), "model_step", self._compile_mode()) in self._cache

    @property
    def single_token_pairs(self) -> frozenset[tuple[int, int]]:
        """Bucket pairs whose general SPMD trace queried ``single_token_rows``."""
        return frozenset(getattr(self, "_single_token_pairs", ()))

    def has_decode_model_step(self, num_tokens: int, padded_num_reqs: int) -> bool:
        """Whether pure-decode windows for ``(num_tokens, padded_num_reqs)`` have a compiled program."""
        pair = (int(num_tokens), int(padded_num_reqs))
        if (*pair, "model_step_decode", self._compile_mode()) in self._cache:
            return True
        traced_decode = traces_decode_layout(*pair) or self._prefer_replicated_residual()
        return traced_decode and pair not in self.single_token_pairs and self.has_model_step(*pair)

    def model_step_key(self, num_tokens: int, padded_num_reqs: int, *, decode_only: bool = False) -> tuple:
        """Return the SPMD ``_cache`` key for ``(num_tokens, padded_num_reqs)``."""
        mode = self._compile_mode()
        decode_key = (int(num_tokens), int(padded_num_reqs), "model_step_decode", mode)
        if decode_only and decode_key in self._cache:
            return decode_key
        return (int(num_tokens), int(padded_num_reqs), "model_step", mode)

    def _backbone_cache_key(self, num_tokens: int, *, use_pipeline_runtime: bool) -> tuple[int, str, str, bool]:
        """Build the cache key for an MPMD backbone variant."""
        effective_use_runtime = bool(use_pipeline_runtime) and getattr(self, "_pipeline_runtime", None) is not None
        return (int(num_tokens), "backbone", self._compile_mode(), effective_use_runtime)

    def _backbone_decode_only(self, num_tokens: int, *, use_pipeline_runtime: bool) -> bool:
        """Whether a backbone bucket traces under ``decode_mode_specs(True)``."""
        return True if use_pipeline_runtime else int(num_tokens) == int(self.max_num_reqs)

    def has_backbone(self, num_tokens: int, *, use_pipeline_runtime: bool = True) -> bool:
        """Whether a backbone variant is compiled for ``num_tokens``."""
        if not self._uses_mpmd_mesh():
            return any(key[0] == int(num_tokens) and key[2] == "model_step" for key in self._cache)
        return self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime) in self._backbone_cache

    def has_lm_head(self, padded_num_reqs: int) -> bool:
        """Whether an LM-head variant is compiled for ``padded_num_reqs``."""
        if not self._uses_mpmd_mesh():
            return any(key[1] == int(padded_num_reqs) and key[2] == "model_step" for key in self._cache)
        return (int(padded_num_reqs), "lm_head", self._compile_mode()) in self._lm_head_cache

    def _project_backbone_output(
        self,
        lm_head_fn: tp.Any,
        graphstate_: tp.Any,
        graphother_: tp.Any,
        backbone_out: BackboneOutputs,
        metadata_: BatchMetadata,
        padded_num_reqs: int,
    ) -> ModelStepOutputs:
        """Gather last-token hidden rows from ``backbone_out`` and run ``lm_head_fn``."""
        logits_indices = metadata_.logits_indices[: int(padded_num_reqs)]
        if self._uses_mpmd_mesh():
            logits_indices = replicate_on_array_mesh(logits_indices, backbone_out.hidden_states)
        gathered_hs = self._place_lm_head_hidden(backbone_out.hidden_states[logits_indices])
        logits = lm_head_fn(graphstate_, graphother_, gathered_hs)
        return ModelStepOutputs(kv_pages=backbone_out.kv_pages, hidden_states=backbone_out.hidden_states, logits=logits)

    def get_compiled(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        use_pipeline_runtime: bool = True,
        decode_only: bool = False,
    ) -> tp.Any:
        """Return the compiled model step (fused SPMD/PP or stitched backbone + LM head)."""
        mode = self._compile_mode()
        if not self._uses_mpmd_mesh():
            return self._cache_lookup(
                self._cache, self.model_step_key(num_tokens, padded_num_reqs, decode_only=decode_only)
            )
        fused_key = (int(num_tokens), int(padded_num_reqs), "model_step", mode)
        if fused_key in self._cache:
            return self._cache_lookup(self._cache, fused_key)
        backbone_fn = self._cache_lookup(
            self._backbone_cache, self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime)
        )
        lm_head_fn = self._cache_lookup(self._lm_head_cache, (int(padded_num_reqs), "lm_head", mode))
        pnr = int(padded_num_reqs)

        def _combined(graphstate_, graphother_, kv_pages_, metadata_):
            backbone_out = backbone_fn(graphstate_, graphother_, kv_pages_, metadata_)
            return self._project_backbone_output(lm_head_fn, graphstate_, graphother_, backbone_out, metadata_, pnr)

        return _combined

    def get_backbone(self, *, num_tokens: int, use_pipeline_runtime: bool = True) -> tp.Any:
        """Look up the compiled backbone executable for ``num_tokens``."""
        return self._cache_lookup(
            self._backbone_cache, self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime)
        )

    def get_lm_head(self, *, padded_num_reqs: int) -> tp.Any:
        """Look up the compiled LM-head executable for ``padded_num_reqs``."""
        return self._cache_lookup(self._lm_head_cache, (int(padded_num_reqs), "lm_head", self._compile_mode()))

    def _call_stage_lm_head(self, stage_fn: tp.Callable[..., jax.Array], *args: tp.Any) -> jax.Array:
        """Invoke a compiled stage-local LM head with the live exported state and post-process."""
        if self._lm_head_state is None:
            raise ValueError("eSurge PP lm_head state was not initialized.")
        return stage_fn(self._lm_head_state, *args, self._lm_head_graphdef, self._lm_head_postprocess)

    def get_pipeline_lm_head(
        self,
        *,
        padded_num_reqs: int,
        part_rows: tuple[int, ...],
        part_token_shapes: tuple[int, ...] | None = None,
    ) -> tp.Any:
        """Return a stage-local PP LM-head callable that gathers and concatenates microbatch hidden parts."""
        mode = self._compile_mode()
        part_rows = tuple(int(x) for x in part_rows)
        if part_token_shapes is None:
            resolved_token_shapes = tuple(max(1, int(rows)) for rows in part_rows)
        else:
            resolved_token_shapes = tuple(max(1, int(tokens)) for tokens in part_token_shapes)
            if len(resolved_token_shapes) != len(part_rows):
                raise ValueError(
                    f"part_token_shapes length ({len(resolved_token_shapes)}) must match part_rows ({len(part_rows)})."
                )
        key = (int(padded_num_reqs), part_rows, resolved_token_shapes, "pipeline_lm_head", mode)
        cached = self._pipeline_lm_head_cache.get(key)
        if cached is not None:
            return cached
        if not self._uses_mpmd_mesh():
            return self.get_lm_head(padded_num_reqs=padded_num_reqs)

        _stage_mesh, mesh_context, logits_sharding, uses_tied, tied_precision = self._stage_lm_head_runtime_spec()
        hidden_dim = self._lm_head_input_dim()
        dtype = self.model.dtype
        dummy_parts, dummy_indices = [], []
        for rows, token_rows in zip(part_rows, resolved_token_shapes, strict=True):
            rows = max(1, int(rows))
            dummy_hs = jnp.zeros((max(rows, int(token_rows)), hidden_dim), dtype=dtype)
            part_sharding = self._lm_head_hidden_sharding(tuple(dummy_hs.shape))
            if part_sharding is not None:
                dummy_hs = jax.device_put(dummy_hs, part_sharding)
            dummy_parts.append(dummy_hs)
            dummy_indices.append(self._place_lm_head_index(jnp.arange(rows, dtype=jnp.int32)))

        jit_kwargs = {"out_shardings": logits_sharding} if logits_sharding is not None else {}

        @jax.jit(static_argnums=(3, 4), **jit_kwargs)
        def _stage_lm_head_from_parts(head_state_, hidden_parts_, index_parts_, head_graphdef, postprocess):
            with mesh_context:
                with jax.named_scope("easydel/esurge/pp_lm_head_from_parts"):
                    with jax.named_scope("easydel/esurge/pp_lm_head_from_parts/gather_hidden_rows"):
                        gathered = tuple(
                            part_hidden[part_indices]
                            for part_hidden, part_indices in zip(hidden_parts_, index_parts_, strict=True)
                        )
                        hs_ = jnp.concatenate(gathered, axis=0)
                        pad_rows = int(padded_num_reqs) - int(hs_.shape[0])
                        if pad_rows > 0:
                            hs_ = jnp.pad(hs_, ((0, pad_rows), (0, 0)))
                        hs_ = hs_[: int(padded_num_reqs)]
                    return _project_stage_lm_head(
                        head_graphdef,
                        head_state_,
                        hs_,
                        uses_tied_projection=uses_tied,
                        postprocess=postprocess,
                        tied_precision=tied_precision,
                        scope="easydel/esurge/pp_lm_head_from_parts",
                    )

        _ = self._call_stage_lm_head(_stage_lm_head_from_parts, tuple(dummy_parts), tuple(dummy_indices))

        def wrapped_lm_head_from_parts(graphstate_, graphother_, hidden_parts_, index_parts_):
            del graphstate_, graphother_
            return self._call_stage_lm_head(
                _stage_lm_head_from_parts,
                tuple(self._place_lm_head_hidden(part) for part in hidden_parts_),
                tuple(self._place_lm_head_index(idx) for idx in index_parts_),
            )

        self._cache_store(self._pipeline_lm_head_cache, key, wrapped_lm_head_from_parts)
        return wrapped_lm_head_from_parts

    def _compile_aot_or_jit(
        self,
        cache: OrderedDict,
        key: tp.Any,
        fn: tp.Any,
        lower_args: tuple[tp.Any, ...],
        jit_wrapper: tp.Callable[..., tp.Any],
        jit_call_args: tuple[tp.Any, ...],
    ) -> tp.Any:
        """Lower+compile ``fn`` in AOT mode or warm ``jit_wrapper`` in JIT mode, then cache under ``key``."""
        if self.use_aot_forward:
            compiled = fn.lower(*lower_args).compile()  # pyright: ignore[reportFunctionMemberAccess]
            self._cache_store(cache, key, compiled)
            return None
        out = jit_wrapper(*jit_call_args)
        self._cache_store(cache, key, jit_wrapper)
        return out

    def compile(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
    ) -> ModelStepOutputs | BackboneOutputs | None:
        """Compile the fused SPMD step, or both backbone and LM head on MPMD."""
        shared = dict(graphdef=graphdef, graphstate=graphstate, graphother=graphother, inputs=inputs)
        if not self._uses_mpmd_mesh():
            return self.compile_model_step(num_tokens=num_tokens, padded_num_reqs=padded_num_reqs, **shared)
        self.graphdef = graphdef
        backbone_out = self.compile_backbone(num_tokens=num_tokens, padded_num_reqs=padded_num_reqs, **shared)
        self.compile_lm_head(padded_num_reqs=padded_num_reqs, **shared)
        return backbone_out

    def compile_model_step(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        decode_layout: bool = False,
    ) -> ModelStepOutputs | None:
        """Compile and cache the fused SPMD model step (or its pure-decode twin)."""
        if self._uses_mpmd_mesh():
            raise RuntimeError("compile_model_step is only used on SPMD meshes.")
        if self._model_step_fn is None:
            raise RuntimeError("SPMD model-step function was not initialized.")

        self.graphdef = graphdef
        pair = (int(num_tokens), int(padded_num_reqs))
        traced_decode = traces_decode_layout(num_tokens, padded_num_reqs) or self._prefer_replicated_residual()
        separate_decode = bool(decode_layout) and (not traced_decode or pair in self.single_token_pairs)
        decode_only = separate_decode or traced_decode
        key = (*pair, "model_step_decode" if separate_decode else "model_step", self._compile_mode())
        if key in self._cache:
            return None
        step_fn = self._model_step_fn_decode if separate_decode else self._model_step_fn
        graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)

        with (
            decode_mode_specs(decode_only),
            single_token_rows(separate_decode),
            record_single_token_rows_queries() as queries,
        ):
            if self.use_aot_forward:
                compiled = None
                if not self._graph_arg_formats_resolved:
                    self._graph_arg_formats_resolved = True
                    auto_fn = (
                        self._build_model_step_fn(
                            kv_pages_template=inputs.kv_pages,
                            graphstate_template=graphstate,
                            graphother_template=graphother,
                            auto_graph_layouts=True,
                        )
                        if decode_only and self._flat_state_args and not self._cache
                        else None
                    )
                    if auto_fn is not None:
                        compiled = self._adopt_decode_graph_layouts(
                            auto_fn,
                            (graphdef, graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata, pair[1]),
                        )
                        graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)
                if compiled is None:
                    compiled = step_fn.lower(  # pyright: ignore[reportFunctionMemberAccess]
                        graphdef, graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata, pair[1]
                    ).compile()
                cached_fn, out = compiled, None
            else:

                def wrapped_model_step(graphstate_, graphother_, kv_pages_, metadata_):
                    return step_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_, padded_num_reqs)

                cached_fn = wrapped_model_step
                out = wrapped_model_step(graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata)
        if queries.asked and not separate_decode:
            self._single_token_pairs.add(pair)
        self._cache_store(self._cache, key, cached_fn)
        return out

    def compile_pipeline_model_step(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
    ) -> ModelStepOutputs | None:
        """Compile and cache the fused MPMD PP model step (backbone + final-stage LM head)."""
        if not self._uses_mpmd_mesh():
            raise RuntimeError("compile_pipeline_model_step is only used on MPMD meshes.")
        if not self.supports_pipeline_model_step:
            return None

        self.graphdef = graphdef
        pnr = int(padded_num_reqs)
        key = (int(num_tokens), pnr, "model_step", self._compile_mode())
        if key in self._cache:
            return None

        kv_t, gs_t, go_t = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        if kv_t is None and inputs is not None:
            self.refresh_kv_pages_template(inputs.kv_pages)
        if gs_t is None or go_t is None:
            self.refresh_graph_templates(graphstate, graphother)
        pipeline_model_step_fn = self._get_pipeline_model_step_fn(pnr, graphdef=self.graphdef)

        def wrapped_pipeline_model_step(graphstate_, graphother_, kv_pages_, metadata_):
            return self._dispatch_pipeline_model_step(
                pipeline_model_step_fn, graphstate_, graphother_, kv_pages_, metadata_, padded_num_reqs=pnr
            )

        with decode_mode_specs(int(num_tokens) == pnr):
            out = wrapped_pipeline_model_step(graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
        self._cache_store(self._cache, key, wrapped_pipeline_model_step)
        return out

    def compile_backbone(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        use_pipeline_runtime: bool = True,
    ) -> BackboneOutputs | None:
        """Compile and cache the transformer backbone for one token bucket."""
        del padded_num_reqs
        self.graphdef = graphdef
        effective_use_runtime = bool(use_pipeline_runtime) and getattr(self, "_pipeline_runtime", None) is not None
        key = self._backbone_cache_key(num_tokens, use_pipeline_runtime=effective_use_runtime)
        if key in self._backbone_cache:
            return None

        decode_only = self._backbone_decode_only(num_tokens, use_pipeline_runtime=effective_use_runtime)
        backbone_fn = self._backbone_fn_decode if decode_only else self._backbone_fn

        if self._uses_mpmd_mesh():

            def wrapped_mpmd(graphstate_, graphother_, kv_pages_, metadata_):
                if effective_use_runtime:
                    return self._dispatch_pipeline_backbone(
                        graphstate_, graphother_, kv_pages_, metadata_, backbone_fn=backbone_fn
                    )
                return backbone_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)

            with decode_mode_specs(decode_only):
                out = wrapped_mpmd(graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
            jax.block_until_ready(out.hidden_states)
            self._cache_store(self._backbone_cache, key, wrapped_mpmd)
            return out

        def wrapped_jit(graphstate_, graphother_, kv_pages_, metadata_):
            return backbone_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)

        with decode_mode_specs(decode_only):
            return self._compile_aot_or_jit(
                self._backbone_cache,
                key,
                backbone_fn,
                (graphdef, graphstate, graphother, inputs.kv_pages, inputs.batch_metadata),
                wrapped_jit,
                (graphstate, graphother, inputs.kv_pages, inputs.batch_metadata),
            )

    def _pp_prepare_key(
        self,
        kind: str,
        num_tokens: int,
        kv_pages: tp.Any,
        metadata: tp.Any,
        *,
        padded_num_reqs: int | None = None,
    ) -> tuple[tp.Hashable, ...]:
        """Build the SpectraX PP ``prepare_cache_key`` tuple."""
        kv_sig = self._kv_prepare_signature(kv_pages, metadata)
        tail = (kv_sig, id(self.graphdef), int(getattr(self, "_weight_generation", 0)))
        if padded_num_reqs is not None:
            return (kind, int(num_tokens), int(padded_num_reqs), *tail)
        return (kind, int(num_tokens), *tail)

    def _dispatch_pp(
        self,
        fn: tp.Any,
        *args: tp.Any,
        prepare_cache_key: tuple[tp.Hashable, ...],
        runtime_static_argnums: tuple[int, ...],
    ) -> tp.Any:
        """Dispatch ``fn(*args)`` through ``pipeline_runtime`` if active, else directly."""
        pipeline_runtime = self.pipeline_runtime
        if pipeline_runtime is None:
            return fn(*args)
        return pipeline_runtime.dispatch(
            fn, *args, prepare_cache_key=prepare_cache_key, runtime_static_argnums=runtime_static_argnums
        )

    def _dispatch_pipeline_backbone(
        self, graphstate_, graphother_, kv_pages_, metadata_, *, backbone_fn=None
    ) -> BackboneOutputs:
        """Run the backbone through the resident PP runtime, falling back to direct dispatch."""
        return self._dispatch_pp(
            self._backbone_fn if backbone_fn is None else backbone_fn,
            self.graphdef,
            graphstate_,
            graphother_,
            kv_pages_,
            metadata_,
            prepare_cache_key=self._pp_prepare_key(
                "backbone", int(metadata_.input_ids_buf.shape[0]), kv_pages_, metadata_
            ),
            runtime_static_argnums=(0, 1, 2),
        )

    def _dispatch_pipeline_model_step(
        self,
        pipeline_model_step_fn: tp.Any,
        graphstate_,
        graphother_,
        kv_pages_,
        metadata_,
        *,
        padded_num_reqs: int,
    ) -> ModelStepOutputs:
        """Run the fused PP model step through the resident PP runtime, falling back to direct dispatch."""
        return self._dispatch_pp(
            pipeline_model_step_fn,
            graphstate_,
            graphother_,
            kv_pages_,
            metadata_,
            prepare_cache_key=self._pp_prepare_key(
                "model_step",
                int(metadata_.input_ids_buf.shape[0]),
                kv_pages_,
                metadata_,
                padded_num_reqs=int(padded_num_reqs),
            ),
            runtime_static_argnums=(0, 1),
        )

    def _build_pipeline_kv_carry_map(
        self,
        graphstate_,
        graphother_,
        kv_pages_,
        metadata_,
        *,
        num_tokens: int,
    ) -> dict[int, dict[int, int]]:
        """Map stage-local KV input leaves to KV output leaves for PP wavefront carry."""
        cache_key = (int(num_tokens), self._kv_prepare_signature(kv_pages_, metadata_))
        cached = self._pipeline_kv_carry_map_cache.get(cache_key)
        if cached is not None:
            return cached

        prepare = getattr(self._backbone_fn_decode, "_mpmd_prepare", None)
        if prepare is None:
            return {}
        fn_outvar_map = prepare(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_).get("fn_outvar_map")
        kv_flat_count = len(jax.tree.leaves(kv_pages_))
        if not fn_outvar_map or kv_flat_count <= 0:
            return {}
        if len(fn_outvar_map) < kv_flat_count:
            raise RuntimeError("MPMD backbone output map is missing KV-cache leaves.")

        kv_flat_start = len(jax.tree.leaves((self.graphdef, graphstate_, graphother_)))
        carry_map: dict[int, dict[int, int]] = {}
        for leaf_offset in range(kv_flat_count):
            mapping = fn_outvar_map[leaf_offset]
            if len(mapping) >= 2 and isinstance(mapping[0], int):
                carry_map.setdefault(int(mapping[0]), {})[kv_flat_start + leaf_offset] = int(mapping[1])
        self._pipeline_kv_carry_map_cache[cache_key] = carry_map
        return carry_map

    def execute_many(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        input_batches: tp.Sequence[tuple[tp.Any, tp.Any, tp.Any, BatchMetadata]],
    ) -> list[ModelStepOutputs]:
        """Execute same-shaped microbatches through the PP wavefront and project logits."""
        if not input_batches:
            return []
        if not self._uses_mpmd_mesh() or self._pipeline_runtime is None or len(input_batches) == 1:
            model_fn = self.get_compiled(
                num_tokens=num_tokens, padded_num_reqs=padded_num_reqs, use_pipeline_runtime=False
            )
            return [model_fn(*batch) for batch in input_batches]

        backbone_outputs = self.execute_backbones_many(num_tokens=num_tokens, input_batches=input_batches)
        lm_head_fn = self.get_lm_head(padded_num_reqs=padded_num_reqs)
        pnr = int(padded_num_reqs)
        return [
            self._project_backbone_output(lm_head_fn, gs, go, backbone_out, metadata_, pnr)
            for (gs, go, _, metadata_), backbone_out in zip(input_batches, backbone_outputs, strict=True)
        ]

    def execute_backbones_many(
        self,
        *,
        num_tokens: int,
        input_batches: tp.Sequence[tuple[tp.Any, tp.Any, tp.Any, BatchMetadata]],
    ) -> list[BackboneOutputs]:
        """Run same-shaped backbone microbatches through SpectraX's PP wavefront executor."""
        if not input_batches:
            return []
        if not self._uses_mpmd_mesh() or self._pipeline_runtime is None or len(input_batches) == 1:
            backbone_fn = self.get_backbone(num_tokens=num_tokens)
            return [backbone_fn(*batch) for batch in input_batches]

        self.get_backbone(num_tokens=num_tokens)
        gs0, go0, kv0, meta0 = input_batches[0]
        carry_map = self._build_pipeline_kv_carry_map(gs0, go0, kv0, meta0, num_tokens=num_tokens)
        return self._pipeline_runtime.dispatch_many(
            self._backbone_fn_decode,
            [(self.graphdef, gs, go, kv, meta) for gs, go, kv, meta in input_batches],
            carry_input_output_map=carry_map,
            prepare_cache_key=self._pp_prepare_key("backbone", num_tokens, kv0, meta0),
            runtime_static_argnums=(0, 1, 2),
        )

    def last_pipeline_stats(self) -> dict[str, float | int]:
        """Return per-step PP dispatch counters for eSurge perf logging."""
        if self._pipeline_runtime is None:
            launches = sum(
                int(getattr(fn, "_mpmd_state", {}).get("forward_stage_launches", 0) or 0)
                for fn in (self._backbone_fn, self._backbone_fn_decode)
            )
            return {"pp_stage_launches": launches} if launches > 0 else {}
        stats = self._pipeline_runtime.last_stats
        result: dict[str, float | int] = {
            "pp_stage_launches": int(stats.stage_launches),
            "pp_stage_dispatch_time": float(stats.stage_dispatch_time),
            "pp_queue_wait_time": float(stats.queue_wait_time),
            "pp_prepare_time": float(stats.prepare_time),
            "pp_assemble_time": float(stats.assemble_time),
            "pp_submit_time": float(stats.submit_time),
        }
        for label, values in (
            ("submit", stats.stage_submit_times_ms),
            ("assemble", stats.stage_assemble_times_ms),
            ("execute", stats.stage_execute_times_ms),
        ):
            for stage_idx, ms in enumerate(values):
                result[f"pp_stage_{stage_idx}_{label}_time"] = float(ms) / 1000.0
        return result

    def compile_lm_head(
        self,
        *,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        hidden_dim: int | None = None,
        dtype: tp.Any = None,
    ) -> None:
        """Compile and cache the LM-head projection for ``padded_num_reqs``."""
        del inputs
        self.graphdef = graphdef
        key = (int(padded_num_reqs), "lm_head", self._compile_mode())
        if key in self._lm_head_cache:
            return

        graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)
        hidden_dim = self._lm_head_input_dim() if hidden_dim is None else hidden_dim
        dtype = self.model.dtype if dtype is None else dtype
        dummy_hs = jnp.zeros((int(padded_num_reqs), int(hidden_dim)), dtype=dtype)

        if self._uses_mpmd_mesh():
            self.refresh_lm_head_state(graphdef=graphdef, graphstate=graphstate, graphother=graphother)
            stage_mesh, mesh_context, logits_sharding, uses_tied, tied_precision = self._stage_lm_head_runtime_spec()
            hidden_sharding = self._lm_head_hidden_sharding(tuple(dummy_hs.shape))
            lm_head_state_sharding = spx.extract_sharding_structure(
                self._lm_head_state, mesh=self.mesh, stage_mesh=stage_mesh
            )
            jit_kwargs: dict[str, tp.Any] = {}
            if hidden_sharding is not None:
                jit_kwargs["in_shardings"] = (lm_head_state_sharding, hidden_sharding)
            if logits_sharding is not None:
                jit_kwargs["out_shardings"] = logits_sharding

            @jax.jit(static_argnums=(2, 3), **jit_kwargs)
            def _stage_lm_head(head_state_, hs_, head_graphdef, postprocess):
                with mesh_context:
                    with jax.named_scope("easydel/esurge/pp_lm_head"):
                        return _project_stage_lm_head(
                            head_graphdef,
                            head_state_,
                            hs_,
                            uses_tied_projection=uses_tied,
                            postprocess=postprocess,
                            tied_precision=tied_precision,
                            scope="easydel/esurge/pp_lm_head",
                        )

            if hidden_sharding is not None:
                dummy_hs = jax.device_put(dummy_hs, hidden_sharding)
            jax.block_until_ready(self._call_stage_lm_head(_stage_lm_head, dummy_hs))

            def wrapped_mpmd_head(graphstate_, graphother_, hs_):
                del graphstate_, graphother_
                return self._call_stage_lm_head(_stage_lm_head, self._place_lm_head_hidden(hs_))

            self._cache_store(self._lm_head_cache, key, wrapped_mpmd_head)
            return

        def wrapped_jit_head(graphstate_, graphother_, hs_):
            return self._lm_head_fn(self.graphdef, graphstate_, graphother_, hs_)

        self._compile_aot_or_jit(
            self._lm_head_cache,
            key,
            self._lm_head_fn,
            (graphdef, graphstate_arg, graphother_arg, dummy_hs),
            wrapped_jit_head,
            (graphstate_arg, graphother_arg, dummy_hs),
        )

    def _build_backbone_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
    ) -> tp.Callable[..., BackboneOutputs]:
        """Build the JIT-compiled transformer backbone (without ``lm_head``)."""
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), int(self.max_num_reqs))
        kv_pages_sharding = self._resolve_sharding_structure(kv_pages_template)
        hidden_out_sharding = self._empty_sharding
        if self._uses_mpmd_mesh():
            hidden_out_sharding = self._lm_head_hidden_sharding((1, self._lm_head_input_dim())) or hidden_out_sharding
        jit_kwargs: dict[str, tp.Any] = {
            "static_argnums": (0,),
            "donate_argnums": (3,),
            "in_shardings": (
                self._resolve_sharding_structure(graphstate_template),
                self._resolve_sharding_structure(graphother_template),
                kv_pages_sharding,
                self._metadata_sharding_template(),
            ),
            "out_shardings": BackboneOutputs(kv_pages=kv_pages_sharding, hidden_states=hidden_out_sharding),
        }
        if self._uses_mpmd_mesh():
            jit_kwargs["mesh"] = self.mesh
            if self.mpmd_scheduler is not None:
                jit_kwargs["schedule"] = self.mpmd_scheduler

        @spx.jit(**jit_kwargs)  # pyright: ignore[reportUntypedFunctionDecorator]
        def _backbone_step(
            graphdef,
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
        ) -> BackboneOutputs:
            with self.model.mesh, jax.named_scope("easydel/esurge/backbone_step"):
                model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))
                output = self._run_model_backbone(
                    model,
                    kv_pages,
                    metadata,
                    num_reqs_max_model_len=num_reqs_max_model_len,
                    scope="easydel/esurge/backbone_step",
                )
                with jax.named_scope("easydel/esurge/backbone_step/output"):
                    return BackboneOutputs(
                        kv_pages=output.past_key_values,
                        hidden_states=self._flatten_model_hidden(output.last_hidden_state),
                    )

        return _backbone_step

    def _get_pipeline_model_step_fn(self, padded_num_reqs: int, *, graphdef: tp.Any) -> tp.Any:
        """Lazily build and cache the fused MPMD PP model step for ``(padded_num_reqs, graphdef)``."""
        key = (int(padded_num_reqs), f"{self._compile_mode()}:{id(graphdef)}")
        cached = self._pipeline_model_step_fn_cache.get(key)
        if cached is not None:
            return cached
        kv_t, gs_t, go_t = self._pipeline_model_step_templates
        fn = self._build_pipeline_model_step_fn(
            kv_pages_template=kv_t,
            graphstate_template=gs_t,
            graphother_template=go_t,
            padded_num_reqs=int(padded_num_reqs),
            graphdef=graphdef,
        )
        self._cache_store(self._pipeline_model_step_fn_cache, key, fn)
        return fn

    def _build_pipeline_model_step_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        padded_num_reqs: int,
        graphdef: tp.Any,
    ) -> tp.Callable[..., ModelStepOutputs]:
        """Build the fused MPMD PP model step (backbone + final-stage gather + LM head)."""
        padded_num_reqs, max_num_reqs = int(padded_num_reqs), int(self.max_num_reqs)
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), max_num_reqs)
        kv_pages_sharding = self._resolve_sharding_structure(kv_pages_template)
        hidden_out_sharding = (
            self._lm_head_hidden_sharding((max(1, max_num_reqs), self._lm_head_input_dim())) or self._empty_sharding
        )
        jit_kwargs: dict[str, tp.Any] = {
            "donate_argnums": (2,),
            "mesh": self.mesh,
            "in_shardings": (
                self._resolve_sharding_structure(graphstate_template),
                self._resolve_sharding_structure(graphother_template),
                kv_pages_sharding,
                self._metadata_sharding_template(),
            ),
            "out_shardings": ModelStepOutputs(
                kv_pages=kv_pages_sharding,
                hidden_states=hidden_out_sharding,
                logits=self._lm_head_replicated_sharding() or self._empty_sharding,
            ),
        }
        if self.mpmd_scheduler is not None:
            jit_kwargs["schedule"] = self.mpmd_scheduler

        @spx.jit(**jit_kwargs)  # pyright: ignore[reportUntypedFunctionDecorator]
        def _pipeline_model_step(
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
        ) -> ModelStepOutputs:
            with self.model.mesh, jax.named_scope("easydel/esurge/pp_model_step"):
                model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))
                output = self._run_model_backbone(
                    model,
                    kv_pages,
                    metadata,
                    num_reqs_max_model_len=num_reqs_max_model_len,
                    scope="easydel/esurge/pp_model_step",
                )
                with jax.named_scope("easydel/esurge/pp_model_step/gather_hidden"):
                    hidden_states = self._flatten_model_hidden(output.last_hidden_state)
                    gathered_hidden_states = hidden_states[metadata.logits_indices[:padded_num_reqs]]
                with jax.named_scope("easydel/esurge/pp_model_step/lm_head"):
                    logits = model.compute_lm_logits(gathered_hidden_states)
                return ModelStepOutputs(
                    kv_pages=output.past_key_values, hidden_states=gathered_hidden_states, logits=logits
                )

        return _pipeline_model_step

    @staticmethod
    def _mesh_axis_product(jax_mesh: tp.Any, axis_spec: tp.Any) -> int:
        """Return the product of mesh axis sizes for a ``PartitionAxis`` entry."""
        if axis_spec is None:
            return 1
        names = axis_spec if isinstance(axis_spec, (tuple, list)) else (axis_spec,)
        prod = 1
        for name in names:
            if isinstance(name, str) and name in jax_mesh.shape:
                prod *= int(jax_mesh.shape[name])
        return prod

    def _prefer_replicated_residual(self) -> bool:
        """Whether dense TP or single-replica ET-MoE SPMD models should keep the residual stream replicated."""
        if self._uses_mpmd_mesh():
            return False
        mesh = getattr(self, "mesh", None)
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        cfg = getattr(getattr(self, "model", None), "config", None)
        partition_axis = getattr(cfg, "partition_axis", None)
        if jax_mesh is None or not hasattr(jax_mesh, "shape") or partition_axis is None:
            return False
        if self._mesh_axis_product(jax_mesh, getattr(partition_axis, "tensor_parallel_axis", None)) <= 1:
            return False
        if self._mesh_axis_product(jax_mesh, getattr(partition_axis, "sequence_axis", None)) > 1:
            return False
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        if text_cfg is None:
            return False
        if bool(getattr(text_cfg, "use_expert_tensor_mode", False)):
            return (
                self._mesh_axis_product(jax_mesh, getattr(partition_axis, "data_parallel_axis", None)) == 1
                and self._mesh_axis_product(jax_mesh, getattr(partition_axis, "fsdp_axis", None)) == 1
            )
        return not any(
            isinstance(getattr(text_cfg, attr, None), int) and getattr(text_cfg, attr) > 1
            for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
        )

    def _resolve_spmd_logits_sharding(self) -> tuple[NamedSharding, str | None]:
        """Return ``(logits_sharding, tp_vocab_axis)`` for vocab-sharded SPMD model-step outputs."""
        if self._uses_mpmd_mesh():
            return self._empty_sharding, None
        mesh = getattr(self, "mesh", None)
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        model = getattr(self, "model", None)
        if jax_mesh is None or not hasattr(jax_mesh, "shape") or model is None:
            return self._empty_sharding, None
        try:
            vocab_size = int(resolve_serving_vocab_size(model))
        except Exception:
            return self._empty_sharding, None
        if vocab_size <= 0:
            return self._empty_sharding, None
        cfg = getattr(model, "config", None)
        resolver = getattr(cfg, "runtime_sharding_resolver", None)
        vocab_axis: tp.Any = None
        if resolver is not None:
            try:
                spec = resolver.resolve(
                    axes=[spx.common_types.VOCAB], mode=spx.common_types.MODE_TRAIN, shape=(vocab_size,)
                )
                vocab_axis = spec[0] if len(spec) > 0 else None
            except Exception:
                vocab_axis = None
        else:
            partition_axis = getattr(cfg, "partition_axis", None)
            if partition_axis is not None:
                vocab_axis = getattr(partition_axis, "vocab_axis", None)
        if isinstance(vocab_axis, (tuple, list)):
            vocab_axis = vocab_axis[0] if len(vocab_axis) == 1 else None
        if not isinstance(vocab_axis, str) or vocab_axis not in jax_mesh.shape:
            return self._empty_sharding, None
        tp_size = int(jax_mesh.shape[vocab_axis])
        if tp_size <= 1 or vocab_size % tp_size != 0:
            return self._empty_sharding, None
        return NamedSharding(jax_mesh, PartitionSpec(None, vocab_axis)), vocab_axis

    def _build_model_step_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        auto_graph_layouts: bool = False,
    ) -> tp.Callable[..., ModelStepOutputs] | None:
        """Build the fused SPMD model step (backbone + LM head + greedy argmax)."""
        max_num_reqs = int(self.max_num_reqs)
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), max_num_reqs)
        kv_pages_sharding = spx.extract_sharding_structure(kv_pages_template, mesh=self.mesh)
        logits_out_sharding, tp_vocab_axis = self._resolve_spmd_logits_sharding()
        gs_sharding = self._graph_arg_sharding(graphstate_template, packer=self._graphstate_packer)
        go_sharding = self._graph_arg_sharding(graphother_template, packer=self._graphother_packer)
        if auto_graph_layouts:
            if not isinstance(gs_sharding, tuple) or not isinstance(go_sharding, tuple):
                return None
            gs_sharding = tuple(Format(Layout.AUTO, s) for s in gs_sharding)
            go_sharding = tuple(Format(Layout.AUTO, s) for s in go_sharding)

        jit_kwargs = {
            "static_argnums": (0, 5),
            "donate_argnums": (3,),
            "in_shardings": (gs_sharding, go_sharding, kv_pages_sharding, self._metadata_sharding_template()),
            "out_shardings": ModelStepOutputs(
                kv_pages=kv_pages_sharding,
                hidden_states=self._empty_sharding,
                logits=logits_out_sharding,
                greedy_tokens=self._empty_sharding,
            ),
        }

        @jax.jit(**jit_kwargs)
        def _model_step(
            graphdef,
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
            padded_num_reqs: int,
        ) -> ModelStepOutputs:
            with self.model.mesh:
                with jax.named_scope("easydel/esurge/spmd_model_step"):
                    model = self._unpack_and_bind(graphdef, graphstate, graphother)
                    main_hidden_enabled = bool(self.main_hidden_enabled)
                    output = self._run_model_backbone(
                        model,
                        kv_pages,
                        metadata,
                        num_reqs_max_model_len=num_reqs_max_model_len,
                        scope="easydel/esurge/spmd_model_step",
                        extra_external={"output_dspark_hidden": True} if main_hidden_enabled else None,
                    )
                    with jax.named_scope("easydel/esurge/spmd_model_step/gather_hidden"):
                        hidden_states = self._flatten_model_hidden(output.last_hidden_state)
                        last_hidden_size = int(hidden_states.shape[-1])
                        if main_hidden_enabled:
                            hidden_states = jnp.concatenate(
                                [
                                    hidden_states,
                                    self._flatten_model_hidden(output.main_hidden).astype(hidden_states.dtype),
                                ],
                                axis=-1,
                            )
                        return_full_hidden = (
                            self.full_hidden_state_max_tokens > 0
                            and int(hidden_states.shape[0]) <= self.full_hidden_state_max_tokens
                        )
                        need_hidden_out = bool(getattr(self, "return_hidden_states", True) or return_full_hidden)
                        project_tokens_directly = int(hidden_states.shape[0]) < int(padded_num_reqs)
                        need_gathered_hidden = (not project_tokens_directly) or (
                            need_hidden_out and not return_full_hidden
                        )
                        gathered_hidden_states = (
                            hidden_states[metadata.logits_indices[:padded_num_reqs]] if need_gathered_hidden else None
                        )
                    with jax.named_scope("easydel/esurge/spmd_model_step/lm_head"):
                        lm_head_inputs = (
                            hidden_states[..., :last_hidden_size]
                            if project_tokens_directly
                            else gathered_hidden_states[..., :last_hidden_size]
                        )
                        logits = model.compute_lm_logits(lm_head_inputs)
                    with jax.named_scope("easydel/esurge/spmd_model_step/greedy_argmax"):
                        jax_mesh = getattr(self.mesh, "jax_mesh", self.mesh)
                        can_local_argmax = (
                            tp_vocab_axis is not None
                            and jax_mesh is not None
                            and tp_vocab_axis in jax_mesh.shape
                            and int(logits.shape[-1]) % int(jax_mesh.shape[tp_vocab_axis]) == 0
                        )
                        greedy_rows = (
                            _vocab_sharded_argmax(logits, jax_mesh, tp_vocab_axis)
                            if can_local_argmax
                            else jnp.argmax(logits, axis=-1).astype(jnp.int32)
                        )
                        if project_tokens_directly:
                            greedy_rows = greedy_rows[metadata.logits_indices[:padded_num_reqs]]
                        greedy_tokens = (
                            jnp.pad(
                                greedy_rows,
                                ((0, max_num_reqs - int(padded_num_reqs)),),
                                constant_values=jnp.int32(-1),
                            )
                            if int(padded_num_reqs) < max_num_reqs
                            else greedy_rows[:max_num_reqs]
                        )
                    returned_hidden_states = (
                        hidden_states
                        if return_full_hidden
                        else (
                            gathered_hidden_states if need_hidden_out else jnp.zeros((1, 1), dtype=hidden_states.dtype)
                        )
                    )
                    return ModelStepOutputs(
                        kv_pages=output.past_key_values,
                        hidden_states=returned_hidden_states,
                        logits=logits,
                        greedy_tokens=greedy_tokens,
                    )

        return _model_step

    def _build_lm_head_fn(
        self,
        *,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
    ) -> tp.Callable[..., jax.Array]:
        """Build the JIT-compiled standalone LM head over pre-gathered ``[padded_num_reqs, hidden]`` rows."""
        sharding = None if self._uses_mpmd_mesh() else self._empty_sharding

        @spx.jit(  # pyright: ignore[reportUntypedFunctionDecorator]
            static_argnums=(0,),
            in_shardings=(
                self._graph_arg_sharding(graphstate_template, packer=self._graphstate_packer),
                self._graph_arg_sharding(graphother_template, packer=self._graphother_packer),
                sharding,
            ),
            out_shardings=sharding,
        )
        def _lm_head_step(graphdef, graphstate, graphother, gathered_hidden_states: jax.Array) -> jax.Array:
            with self.model.mesh, jax.named_scope("easydel/esurge/lm_head_step"):
                model = self._unpack_and_bind(graphdef, graphstate, graphother)
                with jax.named_scope("easydel/esurge/lm_head_step/project"):
                    return model.compute_lm_logits(gathered_hidden_states)

        return _lm_head_step
