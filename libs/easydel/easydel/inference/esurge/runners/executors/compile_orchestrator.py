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

"""Startup compile orchestration and input-tree hash diagnostics for eSurge."""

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
    """Build a matching PyTree of leaf ``(type, shape, dtype, sharding)`` hashes for recompile diffs."""

    def _map(p, x):
        p = key_path_to_str(p)
        meta = f"{type(x)}{getattr(x, 'shape', 'None')}{getattr(x, 'dtype', 'None')}{getattr(x, 'sharding', 'None')}"
        info = (
            f"-{x}"
            if isinstance(x, int | float | bool)
            else f"-{type(x)}-{getattr(x, 'shape', 'None')}-{getattr(x, 'dtype', 'None')}-{getattr(x, 'sharding', 'None')}"
        )
        return hashlib.md5((p + meta).encode()).hexdigest() + info

    return jax.tree_util.tree_map_with_path(
        _map, tree, is_leaf=lambda x: isinstance(x, jax.Array | numpy.ndarray | int | float | bool | None)
    )


def _tree_hash_diff(orgin, new):
    """Compare two ``_tree_hash`` trees, printing any differing leaf paths."""

    def _map(p, t1, t2):
        oo = t1 == t2
        if not oo:
            print(f"path: {key_path_to_str(p)} out: {oo} orgin: {t1} new: {t2}")
        return oo

    return jax.tree_util.tree_map_with_path(_map, orgin, new, is_leaf=lambda x: isinstance(x, str))


class CompileOrchestrator:
    """Startup compile drivers operating on an owning :class:`ExecutionManager`."""

    def __init__(self, manager: "ExecutionManager") -> None:
        """Bind the owning execution manager."""
        self._manager = manager

    @staticmethod
    def _get_feasible_compile_pairs(
        num_tokens_paddings: list[int],
        reqs_padds: list[int],
    ) -> list[tuple[int, int]]:
        """Return schedulable ``(num_tokens, padded_num_reqs)`` pairs where ``reqs <= tokens``."""
        feasible_pairs: list[tuple[int, int]] = []
        min_req_padd = min((int(r) for r in reqs_padds), default=None)
        for num_tokens in num_tokens_paddings:
            t = int(num_tokens)
            matched = [(t, int(r)) for r in reqs_padds if int(r) <= t]
            if matched:
                feasible_pairs.extend(matched)
            elif min_req_padd is not None:
                feasible_pairs.append((t, min_req_padd))
        return feasible_pairs

    @staticmethod
    def _spmd_model_req_bucket(
        num_tokens: int,
        reqs_padds: list[int],
        *,
        prune_infeasible_pairs: bool,
    ) -> int:
        """Select the canonical SPMD model-step request bucket compiled for ``num_tokens``."""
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
        """Return pure-decode ``(num_tokens, padded_num_reqs)`` pairs needing a separate decode twin."""
        compiled_reqs_by_tokens: dict[int, list[int]] = {}
        for t, r in model_compile_pairs:
            compiled_reqs_by_tokens.setdefault(int(t), []).append(int(r))
        for reqs in compiled_reqs_by_tokens.values():
            reqs.sort()
        token_buckets = sorted(compiled_reqs_by_tokens)
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for reqs_padd in sorted({int(r) for r in reqs_padds}):
            num_tokens = next((t for t in token_buckets if t >= reqs_padd), None)
            if num_tokens is None:
                continue
            compiled_reqs = next((r for r in compiled_reqs_by_tokens[num_tokens] if r >= reqs_padd), None)
            if compiled_reqs is None:
                continue
            pair = (num_tokens, compiled_reqs)
            if pair in seen:
                continue
            if (traces_decode_layout(num_tokens, compiled_reqs) or prefer_replicated_residual) and (
                pair not in single_token_pairs
            ):
                continue
            seen.add(pair)
            pairs.append(pair)
        return pairs

    @staticmethod
    def _run_compile_phase(
        phase_name: str,
        items: tp.Sequence[tuple[str, tp.Callable[[], None]]],
        complete_msg: str,
        *,
        after_first: tuple[int, tp.Callable[[], None]] | None = None,
    ) -> None:
        """Execute ``(label, fn)`` compile steps with a ``ProgressLogger`` and optional midpoint hook."""
        progress = ProgressLogger(phase_name, logger)
        total = len(items)
        for idx, (label, fn) in enumerate(items):
            if after_first is not None and idx == after_first[0]:
                after_first[1]()
            progress.update(idx, total, f"Compiling [{idx + 1}/{total}]: {label}")
            fn()
        if after_first is not None and after_first[0] >= total:
            after_first[1]()
        progress.complete(complete_msg)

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
        """Pre-compile model, LM head, sampler, and warmup programs across configured bucket grids."""
        del num_reqs_max_model_len, max_pages_per_req
        mgr = self._manager
        if mgr.use_aot_forward:
            mgr.clear_cache()

        if num_reqs_paddings:
            reqs_padds = sorted({int(n) for n in num_reqs_paddings if 0 < int(n) <= max_num_reqs})
        else:
            ufn = partial(_get_padded_num_reqs_with_upper_limit, min_input_pad=mgr.min_input_pad)
            reqs_padds = sorted({ufn(n, max_num_reqs) for n in range(1, max_num_reqs + 1)})
        if not reqs_padds:
            reqs_padds = [max_num_reqs]

        sampler_ufn = partial(
            _get_padded_num_reqs_with_upper_limit,
            min_input_pad=int(getattr(mgr, "_sampler_min_input_pad", 1)),
        )
        sampler_reqs_padds = sorted({*reqs_padds, *(sampler_ufn(n, max_num_reqs) for n in range(1, max_num_reqs + 1))})
        sampler_compile_pairs = (
            self._get_feasible_compile_pairs(num_tokens_paddings, sampler_reqs_padds)
            if prune_infeasible_pairs
            else [(int(t), int(r)) for t in num_tokens_paddings for r in sampler_reqs_padds]
        )

        model_tokens = sorted({int(t) for t in num_tokens_paddings})
        mgr._model_num_tokens_paddings = model_tokens
        sampler_reqs_to_compile = sorted({int(r) for _, r in sampler_compile_pairs})
        sampler_dummy_tokens = max(model_tokens, default=max_num_reqs)
        common = dict(max_num_reqs=max_num_reqs, metadata=metadata)
        sampler_steps = [
            (
                f"sampler {r:2d} padded requests",
                partial(
                    mgr._compile_sampler_variant,
                    num_tokens=max(int(sampler_dummy_tokens), int(r)),
                    padded_num_reqs=r,
                    **common,
                ),
            )
            for r in sampler_reqs_to_compile
        ]

        if mgr.model.mesh.is_mpmd:
            model_executor = getattr(mgr, "_model_executor", None)
            if bool(getattr(model_executor, "supports_pipeline_model_step", False)):
                pp_pairs = [
                    (int(t), int(r))
                    for t in model_tokens
                    for r in reqs_padds
                    if mgr._should_use_fused_pipeline_model_step(num_tokens=int(t), padded_num_reqs=int(r))
                ]
                pp_steps = [
                    (
                        f"{t:5d} tokens / {r:2d} reqs",
                        partial(mgr._compile_pipeline_model_step_variant, num_tokens=t, padded_num_reqs=r, **common),
                    )
                    for t, r in pp_pairs
                ]
                self._run_compile_phase(
                    "eSurge-pp-model-step", pp_steps, f"All {len(pp_pairs)} fused PP model-step compilations completed"
                )

            backbone_variants = (
                [False, True] if getattr(model_executor, "pipeline_runtime", None) is not None else [False]
            )
            backbone_steps = [
                (
                    f"{t:5d} tokens ({'runtime' if use_rt else 'direct'})",
                    partial(mgr._compile_backbone_variant, num_tokens=t, use_pipeline_runtime=use_rt, **common),
                )
                for t in model_tokens
                for use_rt in backbone_variants
            ]
            self._run_compile_phase(
                "eSurge-backbone", backbone_steps, f"All {len(backbone_steps)} backbone compilations completed"
            )

            lm_head_steps = [
                (f"{r:2d} padded requests", partial(mgr._compile_lm_head_variant, padded_num_reqs=r, **common))
                for r in reqs_padds
            ]
            phase2_steps = [*lm_head_steps, *sampler_steps]
            self._run_compile_phase(
                "eSurge-head-sampler",
                phase2_steps,
                f"All {len(phase2_steps)} lm_head/sampler compilations completed",
                after_first=(len(lm_head_steps), mgr._reset_kv_pages_after_compile_warmup),
            )
            logits_buckets = sorted({*(int(r) for r in reqs_padds), *(int(r) for r in sampler_reqs_to_compile)})
        else:
            spmd_req_bucket_by_tokens = {
                int(t): self._spmd_model_req_bucket(int(t), reqs_padds, prune_infeasible_pairs=prune_infeasible_pairs)
                for t in model_tokens
            }
            mgr._spmd_model_req_bucket_by_tokens = spmd_req_bucket_by_tokens
            model_compile_pairs = [(int(t), spmd_req_bucket_by_tokens[int(t)]) for t in model_tokens]
            model_steps = [
                (
                    f"{t:5d} tokens / {r:2d} reqs",
                    partial(mgr._compile_model_step_variant, num_tokens=t, padded_num_reqs=r, **common),
                )
                for t, r in model_compile_pairs
            ]
            self._run_compile_phase(
                "eSurge-model-step",
                model_steps,
                f"All {len(model_compile_pairs)} fused model-step compilations completed",
            )
            executor = getattr(mgr, "_model_executor", None)
            prefer_replicated = (
                bool(executor._prefer_replicated_residual())
                if hasattr(executor, "_prefer_replicated_residual")
                else False
            )
            decode_pairs = self._decode_layout_pairs(
                model_compile_pairs,
                reqs_padds,
                getattr(executor, "single_token_pairs", frozenset()),
                prefer_replicated_residual=prefer_replicated,
            )
            for num_tokens, reqs_padd in decode_pairs:
                mgr._compile_model_step_variant(
                    num_tokens=num_tokens, padded_num_reqs=reqs_padd, decode_layout=True, **common
                )
            if decode_pairs:
                logger.info(f"Compiled {len(decode_pairs)} decode-layout model-step variants: {decode_pairs}")
            self._run_compile_phase(
                "eSurge-sampler", sampler_steps, f"All {len(sampler_steps)} sampler compilations completed"
            )
            logits_buckets = sorted({min(int(t), int(r)) for t, r in spmd_req_bucket_by_tokens.items()})

        mgr._warm_step_programs(logits_buckets=logits_buckets, sampler_buckets=[int(r) for r in sampler_reqs_to_compile])

    def _compile_model_variant(
        self,
        *,
        already_compiled: bool,
        cfg_tokens: int,
        cfg_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        compile_fn: tp.Callable[..., tp.Any],
        update_kv_pages: bool = True,
        debug_key: str | None = None,
    ) -> None:
        """Build compile inputs, invoke ``compile_fn``, update ``kv_pages`` if returned, and record debug baseline."""
        if already_compiled:
            return
        mgr = self._manager
        graphdef, graphstate, graphother, inputs = mgr.get_compile_configurations(
            mgr.kv_pages, mgr.rng_key, cfg_tokens, max_num_reqs, cfg_reqs, metadata
        )
        out = compile_fn(graphdef=graphdef, graphstate=graphstate, graphother=graphother, inputs=inputs)
        if update_kv_pages and out is not None:
            mgr.kv_pages = out.kv_pages
        if debug_key is not None and mgr.use_aot_forward and mgr._debug_mode:
            mgr._debug_baselines[debug_key] = _tree_hash((graphstate, graphother, inputs))

    def _compile_model_step_variant(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        decode_layout: bool = False,
    ) -> None:
        """Compile the fused SPMD model step (or its decode-layout twin) for one bucket pair."""
        executor = self._manager._model_executor
        has_variant = (
            executor.has_decode_model_step(num_tokens, padded_num_reqs)
            if decode_layout
            else executor.has_model_step(num_tokens, padded_num_reqs)
        )
        self._compile_model_variant(
            already_compiled=has_variant,
            cfg_tokens=num_tokens,
            cfg_reqs=padded_num_reqs,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            compile_fn=partial(
                executor.compile_model_step,
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                decode_layout=decode_layout,
            ),
            update_kv_pages=not self._manager.model.mesh.is_mpmd,
            debug_key=f"{num_tokens}_{padded_num_reqs}_hash_in_model_step",
        )

    def _compile_pipeline_model_step_variant(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
    ) -> None:
        """Compile the fused MPMD PP model step for one token/request bucket."""
        executor = self._manager._model_executor
        if not executor.supports_pipeline_model_step:
            return
        self._compile_model_variant(
            already_compiled=executor.has_model_step(num_tokens, padded_num_reqs),
            cfg_tokens=num_tokens,
            cfg_reqs=padded_num_reqs,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            compile_fn=partial(
                executor.compile_pipeline_model_step,
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
            ),
            update_kv_pages=True,
            debug_key=f"{num_tokens}_{padded_num_reqs}_hash_in_pp_model_step",
        )

    def _compile_backbone_variant(
        self,
        *,
        num_tokens: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        use_pipeline_runtime: bool = True,
    ) -> None:
        """Compile the backbone (direct or resident PP runtime) for one token bucket."""
        executor = self._manager._model_executor
        self._compile_model_variant(
            already_compiled=self._manager._has_backbone_variant(num_tokens, use_pipeline_runtime=use_pipeline_runtime),
            cfg_tokens=num_tokens,
            cfg_reqs=max_num_reqs,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            compile_fn=partial(
                executor.compile_backbone,
                num_tokens=num_tokens,
                padded_num_reqs=num_tokens if use_pipeline_runtime else max_num_reqs,
                use_pipeline_runtime=use_pipeline_runtime,
            ),
            update_kv_pages=True,
            debug_key=f"{num_tokens}_hash_in_backbone",
        )

    def _reset_kv_pages_after_compile_warmup(self, *, force: bool = False) -> None:
        """Reinitialize KV pages after compile warm-up so dummy writes/donations cannot leak into serving."""
        mgr = self._manager
        if not force and not mgr.model.mesh.is_mpmd:
            return
        if not hasattr(mgr, "_cache_quantizer") or not hasattr(mgr, "_cache_masking_details"):
            return
        mgr.kv_pages = None
        gc.collect()
        mgr.kv_pages = mgr._init_operations_cache_with_retry(
            quantizer=mgr._cache_quantizer, masking_details=mgr._cache_masking_details
        )
        mgr._model_executor.refresh_kv_pages_template(mgr.kv_pages)

    def _compile_lm_head_variant(
        self,
        *,
        padded_num_reqs: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
    ) -> None:
        """Compile the standalone LM head for one request bucket."""
        executor = self._manager._model_executor
        self._compile_model_variant(
            already_compiled=executor.has_lm_head(padded_num_reqs),
            cfg_tokens=max_num_reqs,
            cfg_reqs=max_num_reqs,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            compile_fn=partial(executor.compile_lm_head, padded_num_reqs=padded_num_reqs),
            update_kv_pages=False,
            debug_key=None,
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
        """Compile general and greedy sampler variants for ``padded_num_reqs``."""
        mgr = self._manager
        sampler = mgr._sampler_executor
        sampler_key = sampler.cache_key(padded_num_reqs=padded_num_reqs)
        greedy_key = sampler.cache_key(padded_num_reqs=padded_num_reqs, greedy=True)
        if sampler.has(sampler_key) and sampler.has(greedy_key):
            return
        if inputs is None:
            _, _, _, inputs = mgr.get_compile_configurations(
                mgr.kv_pages, mgr.rng_key, num_tokens, max_num_reqs, padded_num_reqs, metadata
            )
        for key, greedy in ((sampler_key, False), (greedy_key, True)):
            if not sampler.has(key):
                sampler.compile(
                    num_tokens=num_tokens,
                    padded_num_reqs=padded_num_reqs,
                    inputs=inputs,
                    metadata=inputs.batch_metadata,
                    greedy=greedy,
                )
        if mgr.use_aot_forward and mgr._debug_mode:
            i32 = numpy.zeros(padded_num_reqs, dtype=numpy.int32)
            f32 = numpy.ones(padded_num_reqs, dtype=numpy.float32)
            b = numpy.ones(padded_num_reqs, dtype=numpy.bool_)
            sampler_inputs = (
                int(padded_num_reqs),
                int(padded_num_reqs),
                int(num_tokens),
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                b,
                f32,
                f32,
                i32,
                f32,
                f32,
                f32,
                f32,
            )
            mgr._debug_baselines[f"{num_tokens}_{padded_num_reqs}_hash_in_sampler"] = _tree_hash(sampler_inputs)
