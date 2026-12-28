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

"""Startup compile orchestration for eSurge execution.

Extracted verbatim from ``ExecutionManager`` (phase 11.4 of the eSurge
modularization). :class:`CompileOrchestrator` owns the startup-only compile
drivers: bucket-grid planning (:meth:`CompileOrchestrator.compile`), the
per-variant compile helpers (SPMD fused model step, MPMD fused PP model step,
backbone, LM head, sampler), and the post-warmup KV-page reset. It reaches
compiled-executor caches, cache pages, and debug baselines through a manager
back-reference; per-variant calls are dispatched *through* the manager's thin
delegators so instance-level overrides (tests) keep intercepting them.

The runtime-path bucket check ``_require_precompiled_variants`` intentionally
stays on ``ExecutionManager`` - it runs on every execute() call, not at
startup.

This module also hosts the ``_tree_hash`` / ``_tree_hash_diff`` debug helpers
used to record and diff compile-time input baselines; ``ExecutionManager``
imports them back for its DEBUG_MODE recompilation diagnostics.
"""

from __future__ import annotations

import gc
import hashlib
import typing as tp
from functools import partial

import jax
import numpy
from eformer.loggings import ProgressLogger, get_logger
from eformer.pytree import key_path_to_str

from easydel.caching import RaggedPagesCacheConfig, UnifiedAttentionCacheConfig

from ..execution_types import StepFunctionInputs
from .model_executor import traces_decode_layout
from .sampler_executor import _get_padded_num_reqs_with_upper_limit

if tp.TYPE_CHECKING:
    from ..execution_manager import ExecutionManager

logger = get_logger("eSurge-CompileOrchestrator")


def _tree_hash(tree):
    """Compute a hash tree for debugging structure/shape/dtype changes.

    Creates a PyTree with the same structure where each leaf is replaced
    by a hash string encoding its type, shape, dtype, and sharding.

    Args:
        tree: PyTree to hash.

    Returns:
        PyTree with same structure where leaves are hash strings encoding
        their original type, shape, dtype, and sharding information.

    Note:
        This is used for debugging recompilation issues by comparing hash
        trees between compilation and execution to detect structural changes.
    """

    def _map(p, x):
        """Hash a single PyTree leaf into a stable string for diffing."""
        p = key_path_to_str(p)
        maybe_info = (
            f"-{type(x)}"
            + "-"
            + str(getattr(x, "shape", "None"))
            + "-"
            + str(getattr(x, "dtype", "None"))
            + "-"
            + str(getattr(x, "sharding", "None"))
        )
        if isinstance(x, int | float | bool):
            maybe_info = f"-{x}"
        return (
            hashlib.md5(
                str(
                    p
                    + str(type(x))
                    + str(getattr(x, "shape", "None"))
                    + str(getattr(x, "dtype", "None"))
                    + str(getattr(x, "sharding", "None"))
                ).encode()
            ).hexdigest()
            + maybe_info
        )

    return jax.tree_util.tree_map_with_path(
        _map,
        tree,
        is_leaf=lambda x: isinstance(
            x,
            jax.Array | numpy.ndarray | int | float | bool | None,
        ),
    )


def _tree_hash_diff(orgin, new):
    """Compare two hash trees and print differences.

    Compares hash trees created by _tree_hash() and prints any paths
    where the hashes differ, helping debug unexpected recompilations.

    Args:
        orgin: Original hash tree (typically from compilation).
        new: New hash tree (typically from execution).

    Returns:
        PyTree of booleans indicating whether each leaf matches.
    """

    def _map(p, t1, t2):
        """Compare two leaf hashes and report mismatches by path."""
        p = key_path_to_str(p)
        oo = t1 == t2
        if not oo:
            print(f"path: {p} out: {oo} orgin: {t1} new: {t2}")
        return oo

    return jax.tree_util.tree_map_with_path(_map, orgin, new, is_leaf=lambda x: isinstance(x, str))


class CompileOrchestrator:
    """Startup compile drivers for ``ExecutionManager``.

    Stateless beyond the manager back-reference: compiled variants live in
    the manager's model/sampler executors, warm-up cache pages on
    ``manager.kv_pages``, and debug hash baselines in
    ``manager._debug_baselines``.
    """

    def __init__(self, manager: "ExecutionManager") -> None:
        """Bind the owning manager.

        Args:
            manager: The :class:`ExecutionManager` whose executors and cache
                pages the compile drivers operate on.
        """
        self._manager = manager

    @staticmethod
    def _get_feasible_compile_pairs(
        num_tokens_paddings: list[int],
        reqs_padds: list[int],
    ) -> list[tuple[int, int]]:
        """Return only schedulable token/request bucket combinations.

        Every scheduled request consumes at least one token in a runner step,
        so a request bucket larger than the token bucket cannot be reached at
        runtime. Pruning those pairs shortens startup and avoids compiling dead
        executables such as `(32 tokens, 256 requests)`.
        """
        feasible_pairs: list[tuple[int, int]] = []
        min_req_padd = min((int(r) for r in reqs_padds), default=None)
        for num_tokens in num_tokens_paddings:
            t = int(num_tokens)
            matched = False
            for reqs_padd in reqs_padds:
                r = int(reqs_padd)
                if r > t:
                    continue
                feasible_pairs.append((t, r))
                matched = True
            if not matched and min_req_padd is not None:
                feasible_pairs.append((t, min_req_padd))
        return feasible_pairs

    @staticmethod
    def _spmd_model_req_bucket(
        num_tokens: int,
        reqs_padds: list[int],
        *,
        prune_infeasible_pairs: bool,
    ) -> int:
        """Select the single SPMD model-step request bucket compiled for ``num_tokens``.

        Because the transformer backbone depends only on ``num_tokens`` and
        LM-head projection over vocab-sharded logits costs <0.05 ms across
        request buckets, compiling one canonical request bucket per token bucket
        eliminates the ``|tokens| x |reqs|`` Cartesian compile grid (cutting
        startup compilation by ~5x) while covering every runtime request count.
        """
        sorted_reqs = sorted({int(r) for r in reqs_padds})
        if not sorted_reqs:
            return int(num_tokens)
        if not prune_infeasible_pairs:
            return sorted_reqs[-1]
        feasible = [r for r in sorted_reqs if r <= int(num_tokens)]
        return feasible[-1] if feasible else sorted_reqs[0]

    @staticmethod
    def _decode_layout_pairs(
        model_compile_pairs: list[tuple[int, int]],
        reqs_padds: list[int],
        single_token_pairs: frozenset[tuple[int, int]] = frozenset(),
        *,
        prefer_replicated_residual: bool = False,
    ) -> list[tuple[int, int]]:
        """Return the pure-decode pairs: at most one per request bucket, where its general program does not serve.

        A pure-decode window of ``r`` requests runs the smallest token bucket ``t >= r``. When ``(t, r)`` is within
        ``DECODE_LAYOUT_MAX_TOKENS_PER_REQ`` (:func:`traces_decode_layout`) and its general trace never asked for the
        single-token promise, its one program already serves those windows. Otherwise (a token-bucket floor far above
        the request bucket, or a model whose layers take a cheaper path when every row holds at most one token,
        ``single_token_pairs``) ``(t, r)`` gets a pure-decode twin of its general program. This adds at most one
        program per request bucket instead of doubling the grid.

        Args:
            model_compile_pairs: The general ``(num_tokens, padded_num_reqs)`` pairs being compiled.
            reqs_padds: Request buckets.
            single_token_pairs: Pairs whose general trace asked for the single-token promise
                (``ModelStepExecutor.single_token_pairs``).

        Returns:
            ``(num_tokens, padded_num_reqs)`` pairs needing a separate pure-decode program.
        """
        compiled_reqs_by_tokens: dict[int, list[int]] = {}
        for t, r in model_compile_pairs:
            compiled_reqs_by_tokens.setdefault(int(t), []).append(int(r))
        for reqs in compiled_reqs_by_tokens.values():
            reqs.sort()
        token_buckets = sorted(compiled_reqs_by_tokens)
        sorted_reqs = sorted({int(r) for r in reqs_padds})
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        if not sorted_reqs:
            return pairs
        max_reqs_padd = sorted_reqs[-1]

        def _maybe_add(num_tokens: int, target_reqs: int, *, allow_largest_fallback: bool = False) -> None:
            reqs_for_t = compiled_reqs_by_tokens[num_tokens]
            compiled_reqs = next((r for r in reqs_for_t if r >= target_reqs), None)
            if compiled_reqs is None:
                if not allow_largest_fallback or not reqs_for_t:
                    return
                compiled_reqs = reqs_for_t[-1]
            pair = (num_tokens, compiled_reqs)
            if pair in seen:
                return
            if (traces_decode_layout(num_tokens, compiled_reqs) or prefer_replicated_residual) and (
                pair not in single_token_pairs
            ):
                return
            seen.add(pair)
            pairs.append(pair)

        reqs_by_token_bucket: dict[int, list[int]] = {}
        for reqs_padd in sorted_reqs:
            num_tokens = next((t for t in token_buckets if t >= reqs_padd), None)
            if num_tokens is not None:
                reqs_by_token_bucket.setdefault(num_tokens, []).append(reqs_padd)

        for num_tokens in token_buckets:
            for reqs_padd in reqs_by_token_bucket.get(num_tokens, ()):
                _maybe_add(num_tokens, reqs_padd)
            if num_tokens <= max_reqs_padd:
                # Any compiled token bucket <= max(sorted_reqs) can serve pure-decode
                # steps of 1..num_tokens active requests (including intermediate token
                # buckets like T=2 or T=16 when sorted_reqs is sparse, e.g. [1,4,8,32,64]).
                target_reqs = next((r for r in sorted_reqs if r >= num_tokens), max_reqs_padd)
                _maybe_add(num_tokens, target_reqs, allow_largest_fallback=True)
        return pairs

    def compile(
        self,
        num_tokens_paddings: list[int],
        num_reqs_max_model_len: int,
        max_pages_per_req: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        num_reqs_paddings: list[int] | None = None,
        prune_infeasible_pairs: bool = True,
    ) -> None:
        """Compile model execution functions for various input configurations.

        Pre-compiles functions for different combinations of token counts and request
        counts to avoid runtime compilation overhead. This enables seamless switching
        between different batch sizes during inference.

        Args:
            num_tokens_paddings: List of token count configurations to compile.
            num_reqs_max_model_len: Maximum number of requests at max model length.
            max_pages_per_req: Maximum number of KV cache pages per request.
            max_num_reqs: Maximum number of concurrent requests.
            metadata: Pages cache metadata containing configuration details.
            prune_infeasible_pairs: Whether to skip compile pairs where the
                padded request bucket exceeds the token bucket. This is only
                safe when runtime compacts interior zero-token rows before
                bucket selection.

        Note:
            Compilation progress is logged using a progress bar. The total number
            of compilations is len(num_tokens_paddings) * number of unique padded
            request counts.

        Example:
            >>> executor.compile(
            ...     num_tokens_paddings=[128, 256, 512, 1024],
            ...     num_reqs_max_model_len=16,
            ...     max_pages_per_req=64,
            ...     max_num_reqs=32,
            ...     metadata=cache_metadata
            ... )
        """

        if self._manager.use_aot_forward:
            self._manager.clear_cache()
        if num_reqs_paddings:
            reqs_padds = sorted({int(n) for n in num_reqs_paddings if 0 < int(n) <= max_num_reqs})
        else:
            ufn = partial(_get_padded_num_reqs_with_upper_limit, min_input_pad=self._manager.min_input_pad)
            reqs_padds = sorted({ufn(n, max_num_reqs) for n in range(1, max_num_reqs + 1)})
        if not reqs_padds:
            reqs_padds = [max_num_reqs]
        sampler_ufn = partial(
            _get_padded_num_reqs_with_upper_limit,
            min_input_pad=int(getattr(self._manager, "_sampler_min_input_pad", 1)),
        )
        sampler_reqs_padds = sorted(
            {
                *reqs_padds,
                *(sampler_ufn(n, max_num_reqs) for n in range(1, max_num_reqs + 1)),
            }
        )
        if prune_infeasible_pairs:
            sampler_compile_pairs = self._get_feasible_compile_pairs(num_tokens_paddings, sampler_reqs_padds)
        else:
            sampler_compile_pairs = [
                (int(num_tokens), int(reqs_padd))
                for num_tokens in num_tokens_paddings
                for reqs_padd in sampler_reqs_padds
            ]

        model_tokens = sorted({int(t) for t in num_tokens_paddings})
        self._manager._model_num_tokens_paddings = model_tokens
        all_reqs_padds = sorted({int(r) for _, r in sampler_compile_pairs})
        sampler_reqs_padds_to_compile = all_reqs_padds
        if self._manager.model.mesh.is_mpmd:
            model_tokens_to_compile = model_tokens
            reqs_to_compile = reqs_padds
            model_executor = getattr(self._manager, "_model_executor", None)

            if bool(getattr(model_executor, "supports_pipeline_model_step", False)):
                pp_model_reqs_to_compile = reqs_to_compile
                pp_model_pairs = [
                    (int(num_tokens), int(reqs_padd))
                    for num_tokens in model_tokens_to_compile
                    for reqs_padd in pp_model_reqs_to_compile
                    if self._manager._should_use_fused_pipeline_model_step(
                        num_tokens=int(num_tokens),
                        padded_num_reqs=int(reqs_padd),
                    )
                ]
                pp_model_progress = ProgressLogger("eSurge-pp-model-step", logger)
                for idx, (num_tokens, reqs_padd) in enumerate(pp_model_pairs):
                    pp_model_progress.update(
                        idx,
                        len(pp_model_pairs),
                        f"Compiling [{idx + 1}/{len(pp_model_pairs)}]: {num_tokens:5d} tokens / {reqs_padd:2d} reqs",
                    )
                    self._manager._compile_pipeline_model_step_variant(
                        num_tokens=num_tokens,
                        padded_num_reqs=reqs_padd,
                        max_num_reqs=max_num_reqs,
                        metadata=metadata,
                    )
                pp_model_progress.complete(f"All {len(pp_model_pairs)} fused PP model-step compilations completed")
            backbone_variants = [False]
            if getattr(model_executor, "pipeline_runtime", None) is not None:
                backbone_variants.append(True)
            backbone_total = len(model_tokens_to_compile) * len(backbone_variants)
            backbone_progress = ProgressLogger("eSurge-backbone", logger)
            backbone_idx = 0
            for num_tokens in model_tokens_to_compile:
                for use_pipeline_runtime in backbone_variants:
                    mode_name = "runtime" if use_pipeline_runtime else "direct"
                    backbone_progress.update(
                        backbone_idx,
                        backbone_total,
                        f"Compiling [{backbone_idx + 1}/{backbone_total}]: {num_tokens:5d} tokens ({mode_name})",
                    )
                    self._manager._compile_backbone_variant(
                        num_tokens=num_tokens,
                        max_num_reqs=max_num_reqs,
                        metadata=metadata,
                        use_pipeline_runtime=use_pipeline_runtime,
                    )
                    backbone_idx += 1
            backbone_progress.complete(f"All {backbone_total} backbone compilations completed")

            lm_head_progress = ProgressLogger("eSurge-head-sampler", logger)
            lm_head_reqs_to_compile = reqs_to_compile
            total_phase2 = len(lm_head_reqs_to_compile) + len(sampler_reqs_padds_to_compile)
            phase2_idx = 0
            for reqs_padd in lm_head_reqs_to_compile:
                lm_head_progress.update(
                    phase2_idx,
                    total_phase2,
                    f"Compiling [{phase2_idx + 1}/{total_phase2}]: {reqs_padd:2d} padded requests",
                )
                self._manager._compile_lm_head_variant(
                    padded_num_reqs=reqs_padd,
                    max_num_reqs=max_num_reqs,
                    metadata=metadata,
                )
                phase2_idx += 1
            self._manager._reset_kv_pages_after_compile_warmup()
        else:
            reqs_to_compile = all_reqs_padds
            spmd_req_bucket_by_tokens = {
                int(num_tokens): self._spmd_model_req_bucket(
                    int(num_tokens),
                    reqs_padds,
                    prune_infeasible_pairs=prune_infeasible_pairs,
                )
                for num_tokens in model_tokens
            }
            self._manager._spmd_model_req_bucket_by_tokens = spmd_req_bucket_by_tokens
            model_compile_pairs = [
                (int(num_tokens), spmd_req_bucket_by_tokens[int(num_tokens)]) for num_tokens in model_tokens
            ]
            model_step_progress = ProgressLogger("eSurge-model-step", logger)
            for idx, (num_tokens, reqs_padd) in enumerate(model_compile_pairs):
                model_step_progress.update(
                    idx,
                    len(model_compile_pairs),
                    f"Compiling [{idx + 1}/{len(model_compile_pairs)}]: {num_tokens:5d} tokens / {reqs_padd:2d} reqs",
                )
                self._manager._compile_model_step_variant(
                    num_tokens=num_tokens,
                    padded_num_reqs=reqs_padd,
                    max_num_reqs=max_num_reqs,
                    metadata=metadata,
                )
            model_step_progress.complete(f"All {len(model_compile_pairs)} fused model-step compilations completed")
            # The general programs are compiled above, so the executor knows which pairs asked for the promise.
            executor = getattr(self._manager, "_model_executor", None)
            prefer_replicated = (
                bool(executor._prefer_replicated_residual())
                if executor is not None and hasattr(executor, "_prefer_replicated_residual")
                else False
            )
            decode_pairs = self._decode_layout_pairs(
                model_compile_pairs,
                reqs_padds,
                getattr(executor, "single_token_pairs", frozenset()),
                prefer_replicated_residual=prefer_replicated,
            )
            for num_tokens, reqs_padd in decode_pairs:
                self._manager._compile_model_step_variant(
                    num_tokens=num_tokens,
                    padded_num_reqs=reqs_padd,
                    max_num_reqs=max_num_reqs,
                    metadata=metadata,
                    decode_layout=True,
                )
            if decode_pairs:
                logger.info(f"Compiled {len(decode_pairs)} decode-layout model-step variants: {decode_pairs}")

            lm_head_progress = ProgressLogger("eSurge-sampler", logger)
            total_phase2 = len(sampler_reqs_padds_to_compile)
            phase2_idx = 0
        sampler_dummy_tokens = max(model_tokens, default=max_num_reqs)
        for reqs_padd in sampler_reqs_padds_to_compile:
            num_tokens = max(int(sampler_dummy_tokens), int(reqs_padd))
            lm_head_progress.update(
                phase2_idx,
                total_phase2,
                f"Compiling [{phase2_idx + 1}/{total_phase2}]: sampler {reqs_padd:2d} padded requests",
            )
            self._manager._compile_sampler_variant(
                num_tokens=num_tokens,
                max_num_reqs=max_num_reqs,
                padded_num_reqs=reqs_padd,
                metadata=metadata,
            )
            phase2_idx += 1
        if self._manager.model.mesh.is_mpmd:
            lm_head_progress.complete(f"All {total_phase2} lm_head/sampler compilations completed")
        else:
            lm_head_progress.complete(f"All {total_phase2} sampler compilations completed")
        # Logits rows follow min(num_tokens, padded_num_reqs) on SPMD (token-indexed
        # direct projection when num_tokens < padded_num_reqs), and the model request
        # buckets (plus sampler buckets for fused PP) on MPMD.
        if self._manager.model.mesh.is_mpmd:
            logits_buckets = sorted({*(int(r) for r in reqs_padds), *(int(r) for r in sampler_reqs_padds_to_compile)})
        else:
            logits_buckets = sorted({min(int(t), int(r)) for t, r in spmd_req_bucket_by_tokens.items()})
        self._manager._warm_step_programs(
            logits_buckets=logits_buckets,
            sampler_buckets=[int(r) for r in sampler_reqs_padds_to_compile],
        )
        if not self._manager.model.mesh.is_mpmd:
            from easydel.caching import CompressedWindowCache
            from easydel.caching.compressed_window import SharedCompressedWindowCache

            if isinstance(self._manager.kv_pages, CompressedWindowCache | SharedCompressedWindowCache):
                cw_views = [v for v in getattr(self._manager.kv_pages, "views", ()) if v is not None]
                cw_slots = int(cw_views[0].cache_position.shape[0]) if cw_views else int(max_num_reqs)
                self._manager.kv_pages = self._manager.kv_pages.reset_slots(numpy.arange(cw_slots, dtype=numpy.int32))

    def _compile_model_step_variant(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        decode_layout: bool = False,
    ) -> None:
        """Compile the fused SPMD model step for one token/request bucket pair.

        ``decode_layout=True`` compiles the pair's decode-layout variant for pure-decode windows.
        """
        executor = self._manager._model_executor
        if decode_layout:
            if executor.has_decode_model_step(num_tokens, padded_num_reqs):
                return
        elif executor.has_model_step(num_tokens, padded_num_reqs):
            return

        compargs = self._manager.get_compile_configurations(
            self._manager.kv_pages,
            self._manager.rng_key,
            num_tokens,
            max_num_reqs,
            padded_num_reqs,
            metadata,
        )
        graphdef, graphstate, graphother, inputs = compargs
        model_out = self._manager._model_executor.compile_model_step(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
            decode_layout=decode_layout,
        )
        if model_out is not None and not self._manager.model.mesh.is_mpmd:
            self._manager.kv_pages = model_out.kv_pages
        if self._manager.use_aot_forward and self._manager._debug_mode:
            warm_args = (graphstate, graphother, inputs)
            self._manager._debug_baselines[f"{num_tokens}_{padded_num_reqs}_hash_in_model_step"] = _tree_hash(warm_args)

    def _compile_pipeline_model_step_variant(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
    ) -> None:
        """Compile the fused MPMD PP model step for one token/request bucket."""
        if not self._manager._model_executor.supports_pipeline_model_step:
            return
        if self._manager._model_executor.has_model_step(num_tokens, padded_num_reqs):
            return

        compargs = self._manager.get_compile_configurations(
            self._manager.kv_pages,
            self._manager.rng_key,
            num_tokens,
            max_num_reqs,
            padded_num_reqs,
            metadata,
        )
        graphdef, graphstate, graphother, inputs = compargs
        model_out = self._manager._model_executor.compile_pipeline_model_step(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
        )
        if model_out is not None:
            self._manager.kv_pages = model_out.kv_pages
        if self._manager.use_aot_forward and self._manager._debug_mode:
            warm_args = (graphstate, graphother, inputs)
            self._manager._debug_baselines[f"{num_tokens}_{padded_num_reqs}_hash_in_pp_model_step"] = _tree_hash(
                warm_args
            )

    def _compile_backbone_variant(
        self,
        *,
        num_tokens: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        use_pipeline_runtime: bool = True,
    ) -> None:
        """Compile the backbone (transformer forward) for a token bucket.

        Keyed by ``num_tokens`` only.  Uses ``max_num_reqs`` as the dummy
        ``padded_num_reqs`` for the warm-up input shapes (metadata shapes are
        fixed); the decode-layout request bucket passed to
        :meth:`ModelStepExecutor.compile_backbone` depends on the variant -
        see the call-site comment.
        """
        if self._manager._has_backbone_variant(num_tokens, use_pipeline_runtime=use_pipeline_runtime):
            return

        compargs = self._manager.get_compile_configurations(
            self._manager.kv_pages,
            self._manager.rng_key,
            num_tokens,
            max_num_reqs,
            max_num_reqs,  # padded_num_reqs = max_num_reqs (shapes are fixed)
            metadata,
        )
        graphdef, graphstate, graphother, inputs = compargs
        # The resident PP-runtime variant only ever serves decode wavefronts,
        # where every request contributes exactly one token - its real request
        # bucket IS the token bucket, so it traces under the decode layout.
        # The direct-dispatch variant serves mixed prefill windows and keeps
        # the conservative max_num_reqs bucket (decode layout only when the
        # token bucket equals max_num_reqs, the historical behavior).
        backbone_out = self._manager._model_executor.compile_backbone(
            num_tokens=num_tokens,
            padded_num_reqs=num_tokens if use_pipeline_runtime else max_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
            use_pipeline_runtime=use_pipeline_runtime,
        )
        if backbone_out is not None:
            self._manager.kv_pages = backbone_out.kv_pages
        if self._manager.use_aot_forward and self._manager._debug_mode:
            warm_args = (graphstate, graphother, inputs)
            self._manager._debug_baselines[f"{num_tokens}_hash_in_backbone"] = _tree_hash(warm_args)

    def _reset_kv_pages_after_compile_warmup(self, *, force: bool = False) -> None:
        """Replace compile warm-up cache pages with fresh runtime pages.

        Upfront MPMD compilation executes the same donated backbone functions
        used by decode. That makes compilation truthful, but the warm-up inputs
        are dummy schedules and dummy page tables. Reinitializing here prevents
        deleted donated buffers and dummy KV writes from leaking into the first
        user request while preserving the compiled executables in the executor
        caches.

        Args:
            force: Rebuild on any mesh, not only MPMD: a warm-up or timing step that raised may have consumed the
                donated cache, so the live pages can no longer be trusted.
        """
        if not force and not self._manager.model.mesh.is_mpmd:
            return
        if not hasattr(self._manager, "_cache_quantizer") or not hasattr(self._manager, "_cache_masking_details"):
            return
        self._manager.kv_pages = None
        gc.collect()
        self._manager.kv_pages = self._manager._init_operations_cache_with_retry(
            quantizer=self._manager._cache_quantizer,
            masking_details=self._manager._cache_masking_details,
        )
        self._manager._model_executor.refresh_kv_pages_template(self._manager.kv_pages)

    def _compile_lm_head_variant(
        self,
        *,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
    ) -> None:
        """Compile the lm_head (gather + project) for a request bucket.

        Keyed by ``padded_num_reqs`` only.
        """
        if self._manager._model_executor.has_lm_head(padded_num_reqs):
            return

        # We need graphdef/graphstate/graphother for the lm_head compilation.
        # num_tokens is irrelevant for lm_head - use max_num_reqs as a safe dummy.
        compargs = self._manager.get_compile_configurations(
            self._manager.kv_pages,
            self._manager.rng_key,
            max_num_reqs,  # num_tokens (irrelevant for lm_head, just needs valid value)
            max_num_reqs,
            max_num_reqs,
            metadata,
        )
        graphdef, graphstate, graphother, inputs = compargs
        self._manager._model_executor.compile_lm_head(
            padded_num_reqs=padded_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
        )

    def _compile_sampler_variant(
        self,
        *,
        num_tokens: int,
        max_num_reqs: int,
        padded_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        inputs: StepFunctionInputs | None = None,
    ) -> None:
        """Compile a sampler variant without requiring a matching model variant."""
        sampler_key = self._manager._sampler_executor.cache_key(padded_num_reqs=padded_num_reqs)
        greedy_sampler_key = self._manager._sampler_executor.cache_key(padded_num_reqs=padded_num_reqs, greedy=True)
        if self._manager._sampler_executor.has(sampler_key) and self._manager._sampler_executor.has(greedy_sampler_key):
            return
        if inputs is None:
            _, _, _, inputs = self._manager.get_compile_configurations(
                self._manager.kv_pages,
                self._manager.rng_key,
                num_tokens,
                max_num_reqs,
                padded_num_reqs,
                metadata,
            )
        if not self._manager._sampler_executor.has(sampler_key):
            self._manager._sampler_executor.compile(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                inputs=inputs,
                metadata=inputs.batch_metadata,
            )
        if not self._manager._sampler_executor.has(greedy_sampler_key):
            self._manager._sampler_executor.compile(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                inputs=inputs,
                metadata=inputs.batch_metadata,
                greedy=True,
            )
        if self._manager.use_aot_forward and self._manager._debug_mode:
            # ExecutionManager diagnoses the compact *host* window, not the
            # six packed device arguments consumed by the executable. Keep this
            # baseline on precisely that ABI (including Python scalar counts).
            i32 = numpy.zeros(padded_num_reqs, dtype=numpy.int32)
            f32 = numpy.ones(padded_num_reqs, dtype=numpy.float32)
            sampler_inputs = (
                int(padded_num_reqs),
                int(padded_num_reqs),
                int(num_tokens),
                i32,  # gather positions
                i32,  # sampling seeds
                i32,  # scatter positions
                i32,  # window rows
                i32,  # scheduled
                i32,  # sequence lengths
                numpy.ones(padded_num_reqs, dtype=numpy.bool_),
                f32,  # temperature
                f32,  # top-p
                i32,  # top-k
                f32,  # min-p
                f32,  # frequency penalty
                f32,  # presence penalty
                f32,  # repetition penalty
            )
            self._manager._debug_baselines[f"{num_tokens}_{padded_num_reqs}_hash_in_sampler"] = _tree_hash(
                sampler_inputs
            )
