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

"""VLM prompt-prefill helpers, bucketed vision JITs, and host scratch buffers for eSurge."""

from __future__ import annotations

import inspect
import typing
import uuid
import weakref

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.utils.graph_jit import module_jit

from ..multimodal.cache import VisionEncoderCache
from ..multimodal.side_inputs import model_needs_token_types, prefill_embeds_dtype
from ..multimodal.types import compute_content_hash
from ..utils import model_uses_mrope

if typing.TYPE_CHECKING:
    from .states import CachedRequestState

logger = get_logger("eSurge")

_MODALITIES: tuple[tuple[str, str, str], ...] = (
    ("image", "pixel_values", "image_grid_thw"),
    ("video", "pixel_values_videos", "video_grid_thw"),
)


def _accepts_keyword(fn: typing.Callable, name: str) -> bool:
    """Return whether ``fn`` accepts ``name`` as a keyword (explicitly or via ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return params[name].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _declares_parameter(fn: typing.Callable | None, name: str) -> bool:
    """Return whether ``fn`` explicitly declares ``name`` (excluding ``**kwargs``)."""
    if fn is None:
        return False
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _to_host_array(value: typing.Any) -> np.ndarray:
    """Materialize a JAX or NumPy array as a host NumPy array."""
    return value if isinstance(value, np.ndarray) else np.asarray(jax.device_get(value))


def _normalize_grid(grid: typing.Any, *, dtype: typing.Any = None) -> np.ndarray | None:
    """Normalize a 1D ``[3]`` or 2D ``[N, 3]`` grid to a NumPy array, preserving ``None``."""
    if grid is None:
        return None
    arr = np.asarray(grid, dtype=dtype) if dtype is not None else np.asarray(grid)
    if arr.ndim == 1 and arr.shape[0] == 3:
        arr = arr.reshape(1, 3)
    return arr


def _grids_equal(a: typing.Any, b: typing.Any) -> bool:
    """Compare two THW grids after reshaping to ``[-1, 3]``."""
    return bool(np.array_equal(np.asarray(a).reshape(-1, 3), np.asarray(b).reshape(-1, 3)))


def _feature_grid(feature: typing.Any) -> typing.Any:
    """Return a feature's explicit ``grid_thw`` or its cached ``_esurge_vision_grid_thw``."""
    return feature.grid_thw if feature.grid_thw is not None else getattr(feature, "_esurge_vision_grid_thw", None)


def _concat_grids(grids: typing.Sequence[typing.Any]) -> np.ndarray:
    """Concatenate THW grid entries along axis 0 as ``[-1, 3]``."""
    return np.concatenate([np.asarray(g).reshape(-1, 3) for g in grids], axis=0)


def _grid_cache_hash(grid: typing.Any) -> str:
    """Hash a normalized int64 grid for cache keys."""
    arr = _normalize_grid(grid, dtype=np.int64)
    return "none" if arr is None else compute_content_hash(np.ascontiguousarray(arr))


def _modality_features(req_state: typing.Any, modality: str) -> list[typing.Any]:
    """Return request ``mm_features`` matching ``modality``."""
    return [f for f in (getattr(req_state, "mm_features", None) or ()) if getattr(f, "modality", None) == modality]


def _resolve_embed_param(embed_fn: typing.Callable | None, modality: str) -> str | None:
    """Return ``{modality}_embeds`` or ``{modality}_features`` if explicitly declared by ``embed_fn``."""
    return next((p for p in (f"{modality}_embeds", f"{modality}_features") if _declares_parameter(embed_fn, p)), None)


def _call_visual_features(fn: typing.Callable, pixels: jax.Array, grid, max_grid_size, *, prefix: str):
    """Call ``get_{image,video}_features`` and normalize output to ``(merged_embeds, deepstack_tuple)``."""
    kwargs = {f"{prefix}_grid_thw": grid} if _accepts_keyword(fn, f"{prefix}_grid_thw") else {}
    if max_grid_size is not None and _accepts_keyword(fn, f"{prefix}_max_grid_size"):
        kwargs[f"{prefix}_max_grid_size"] = max_grid_size
    result = fn(pixels, **kwargs)
    if isinstance(result, (tuple, list)) and len(result) == 2 and isinstance(result[0], (tuple, list)):
        embeds, deepstack = result
    else:
        embeds, deepstack = result, None
    if isinstance(embeds, (tuple, list)):
        embeds = jnp.concatenate(tuple(embeds), axis=0)
    elif embeds.ndim > 2:
        embeds = embeds.reshape(-1, embeds.shape[-1])
    return embeds, () if deepstack is None else tuple(deepstack)


def _make_features_body(modality: str) -> typing.Callable:
    """Build a weight-free traced body calling ``model.get_{modality}_features``."""
    grid_kw = f"{modality}_grid_thw"
    max_kw = f"{modality}_max_grid_size"
    method = f"get_{modality}_features"

    def _body(model: typing.Any, pixels: jax.Array, **kwargs: typing.Any):
        return _call_visual_features(
            getattr(model, method), pixels, kwargs[grid_kw], kwargs.get(max_kw), prefix=modality
        )

    _body.__name__ = f"_{modality}_features_body"
    return _body


_FEATURES_BODIES = {modality: _make_features_body(modality) for modality in ("image", "video")}
_image_features_body = _FEATURES_BODIES["image"]
_video_features_body = _FEATURES_BODIES["video"]


def _get_modality_features_jit(helper: typing.Any, modality: str) -> typing.Callable:
    """Return or lazily build the ``module_jit`` closure for ``modality`` on ``helper``."""
    attr = f"{modality}_features_jit"
    fn = getattr(helper, attr)
    if fn is None:
        fn = module_jit(
            _FEATURES_BODIES[modality],
            helper.model_getter,
            static_argnames=(f"{modality}_grid_thw", f"{modality}_max_grid_size"),
        )
        setattr(helper, attr, fn)
    return fn


def pack_vlm_window_buffers(
    *,
    cpu_buffers: tuple[
        np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, list[np.ndarray] | None
    ],
    uses_mrope_model: bool,
    req_ids_window: typing.Sequence[str | None],
    window_row_indices: np.ndarray,
    model_scheduled_list: typing.Sequence[int],
    requests: dict[str, CachedRequestState],
    num_computed_tokens: np.ndarray,
    token_offsets: np.ndarray,
    precompute_fn: typing.Callable[[CachedRequestState], None],
) -> None:
    """Populate host VLM embedding, mRoPE, and DeepStack buffers for a scheduled window."""
    prefill_embeds_cpu, prefill_embeds_mask_cpu, mrope_pos_cpu, visual_pos_masks_cpu, deepstack_cpu = cpu_buffers
    for rid in req_ids_window:
        req_state = requests.get(rid) if rid is not None else None
        if req_state is not None and req_state.has_vision and not req_state.vision_processed:
            precompute_fn(req_state)

    visual_off = 0
    for req_idx in np.argsort(token_offsets, kind="stable"):
        n = int(model_scheduled_list[req_idx])
        if n <= 0:
            continue
        rid = req_ids_window[req_idx]
        off = int(token_offsets[req_idx])
        req_state = requests.get(rid) if rid is not None else None
        start_tok = int(num_computed_tokens[int(window_row_indices[req_idx])])
        end_tok = start_tok + n
        prompt_end = min(end_tok, req_state.num_prompt_tokens) if req_state is not None else start_tok
        prompt_n = max(0, int(prompt_end - start_tok))

        if uses_mrope_model and mrope_pos_cpu is not None:
            mrope_n = prompt_n if (req_state is not None and req_state.prefill_position_ids is not None) else 0
            if mrope_n > 0:
                mrope_pos_cpu[:, off : off + mrope_n] = req_state.prefill_position_ids[
                    :, start_tok : start_tok + mrope_n
                ]
            if mrope_n < n:
                delta = (
                    int(np.asarray(req_state.prefill_rope_deltas).reshape(-1)[0])
                    if req_state is not None and req_state.prefill_rope_deltas is not None
                    else 0
                )
                idxs = np.arange(start_tok + mrope_n, end_tok, dtype=np.int32) + np.int32(delta)
                mrope_pos_cpu[:, off + mrope_n : off + n] = np.broadcast_to(idxs[None, :], (3, idxs.shape[0]))

        if (
            prompt_n > 0
            and prefill_embeds_cpu is not None
            and prefill_embeds_mask_cpu is not None
            and req_state is not None
            and req_state.prefill_inputs_embeds is not None
        ):
            prefill_embeds_cpu[off : off + prompt_n] = req_state.prefill_inputs_embeds[start_tok:prompt_end]
            prefill_embeds_mask_cpu[off : off + prompt_n] = True
            if visual_pos_masks_cpu is not None and req_state.prefill_visual_pos_masks is not None:
                mask_slice = req_state.prefill_visual_pos_masks[start_tok:prompt_end]
                visual_pos_masks_cpu[off : off + prompt_n] = mask_slice
                num_in = int(mask_slice.sum())
                if (
                    uses_mrope_model
                    and num_in
                    and deepstack_cpu is not None
                    and req_state.prefill_deepstack_visual_embeds is not None
                ):
                    num_before = int(req_state.prefill_visual_pos_masks[:start_tok].sum())
                    for buf, ds_layer in zip(deepstack_cpu, req_state.prefill_deepstack_visual_embeds, strict=False):
                        buf[visual_off : visual_off + num_in] = ds_layer[num_before : num_before + num_in]
                    visual_off += num_in


class VlmPrefillHelper:
    """Vision-language prefill precompute, bucketed vision JITs, and host scratch buffers."""

    def __init__(
        self,
        *,
        model_getter: typing.Callable[[], typing.Any],
        metadata: typing.Any,
        compile_vision_encoder: bool,
        vision_patch_buckets: list[int] | None,
        max_num_batched_tokens: int,
        max_num_tokens: int,
        vision_cache: VisionEncoderCache | None = None,
    ) -> None:
        """Initialize the helper and normalize vision-compilation knobs."""
        self.model_getter = model_getter
        self.vision_cache = vision_cache
        self._vision_cache_model_ref = None
        self._vision_cache_namespace = uuid.uuid4().hex
        self.metadata = metadata
        self.compile_vision_encoder = bool(compile_vision_encoder)
        self.vision_patch_buckets = (
            [int(bucket) for bucket in vision_patch_buckets] if vision_patch_buckets is not None else None
        )
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.max_num_tokens = int(max_num_tokens)
        self.image_features_jit: typing.Callable | None = None
        self.video_features_jit: typing.Callable | None = None
        self.vision_jit_disabled = False
        self.cpu_buffers: dict[int, tuple[typing.Any, ...]] = {}

    def reset_vision_cache(self) -> None:
        """Invalidate encoder results after an in-place weight update."""
        self._vision_cache_namespace = uuid.uuid4().hex
        model = self.model_getter() if callable(self.model_getter) else None
        self._vision_cache_model_ref = weakref.ref(model) if model is not None else None

    def reset_vision_jits(self) -> None:
        """Drop cached vision JIT closures and re-enable compiled vision attempts."""
        self.image_features_jit = self.video_features_jit = None
        self.vision_jit_disabled = False

    def close(self) -> None:
        """Release cached vision buffers, JIT helpers, and runner model getter."""
        self.reset_cpu_buffers()
        self.image_features_jit = self.video_features_jit = self._vision_cache_model_ref = None
        self.vision_cache = self.model_getter = None

    def _vision_cache_identity(self) -> str:
        previous = self._vision_cache_model_ref() if self._vision_cache_model_ref is not None else None
        if self.model_getter() is not previous:
            self.reset_vision_cache()
        return self._vision_cache_namespace

    def _vision_config(self) -> typing.Any:
        return getattr(getattr(self.model_getter(), "config", None), "vision_config", None)

    def _expected_deepstack_layers(self) -> int:
        indexes = getattr(self._vision_config(), "deepstack_visual_indexes", None)
        return len(indexes) if indexes else 0

    def _encode_visual(self, encode_fn: typing.Callable, pixels: typing.Any, grid: typing.Any, modality: str):
        return self._encoded_vision_features(
            pixels,
            grid,
            modality=modality,
            encode=lambda: _call_visual_features(
                encode_fn, jnp.asarray(pixels), grid, self.max_grid_size(self.static_grid_thw(grid)), prefix=modality
            ),
        )

    def _finish_prefill_vision(self, req_state: CachedRequestState) -> None:
        if self._can_rebuild_from_cached_features(req_state) and hasattr(req_state, "clear_vision_data"):
            req_state.clear_vision_data()
        else:
            req_state._vision_processed = True

    def _set_feature_cache_state(
        self,
        feature: typing.Any,
        embeddings: typing.Any,
        deepstack: tuple[typing.Any, ...] | None,
        grid: typing.Any,
        *,
        identity: str | None = None,
        store_in_cache: bool = False,
        modality: str | None = None,
    ) -> None:
        """Attach cached embeddings, optional deepstack layers, identity, and grid to ``feature``."""
        feat_grid = None if grid is None else np.array(grid, copy=True)
        feature.set_cached_embeddings(embeddings)
        if deepstack is not None:
            feature._esurge_deepstack_embeddings = tuple(deepstack)
        feature._esurge_vision_cache_identity = self._vision_cache_identity() if identity is None else identity
        feature._esurge_vision_grid_thw = feat_grid
        if store_in_cache and modality is not None:
            self._store_feature_in_vision_cache(
                feature, modality, embeddings, () if deepstack is None else tuple(deepstack), feat_grid
            )

    def _encoded_vision_features(self, pixels, grid, *, modality: str, encode: typing.Callable):
        """Cache host-resident encoder outputs (including deepstack leaves) keyed by content and weight version."""
        key = None
        if self.vision_cache is not None:
            key = (
                f"encoder:{self._vision_cache_identity()}:{modality}:"
                f"{compute_content_hash(pixels)}:{_grid_cache_hash(grid)}"
            )
            cached = self.vision_cache.get(key)
            if cached is not None:
                return cached
        result = encode()
        if key is not None:
            result = (_to_host_array(result[0]), tuple(_to_host_array(x) for x in result[1]))
            self.vision_cache.put(key, result)
        return result

    def _feature_cache_key(self, feature: typing.Any, modality: str) -> str | None:
        mm_hash = getattr(feature, "mm_hash", None)
        return None if not mm_hash else f"feature:{self._vision_cache_identity()}:{modality}:{mm_hash}"

    def _store_feature_in_vision_cache(
        self,
        feature: typing.Any,
        modality: str,
        embeddings: typing.Any,
        deepstack: tuple[typing.Any, ...],
        grid: np.ndarray | None,
    ) -> None:
        if self.vision_cache is None:
            return
        key = self._feature_cache_key(feature, modality)
        if key is None:
            return
        self.vision_cache.put(
            key,
            (
                _to_host_array(embeddings),
                tuple(_to_host_array(layer) for layer in deepstack),
                None if grid is None else np.array(grid, copy=True),
            ),
        )

    def _hydrate_feature_from_vision_cache(self, feature: typing.Any, modality: str) -> bool:
        """Hydrate a pixel-less feature from the shared cache by ``mm_hash`` if present."""
        if (
            self.vision_cache is None
            or feature.pixel_values is not None
            or getattr(feature, "has_cached_embeddings", False)
        ):
            return False
        key = self._feature_cache_key(feature, modality)
        cached = None if key is None else self.vision_cache.get(key)
        if cached is None:
            return False
        if isinstance(cached, tuple) and len(cached) == 3:
            embeds_host, ds_host, grid_copy = cached
        elif isinstance(cached, tuple) and len(cached) == 2:
            embeds_host, ds_host = cached
            grid_copy = None
        else:
            embeds_host, ds_host, grid_copy = cached, (), None
        if feature.grid_thw is not None and grid_copy is not None and not _grids_equal(feature.grid_thw, grid_copy):
            raise ValueError("Cached vision embeddings have a different grid; resubmit the raw media.")
        self._set_feature_cache_state(feature, embeds_host, ds_host, grid_copy)
        return True

    def _hydrate_modality_features(self, features: typing.Sequence[typing.Any], modality: str | None = None) -> None:
        for feature in features:
            if feature.pixel_values is None and not getattr(feature, "has_cached_embeddings", False):
                self._hydrate_feature_from_vision_cache(
                    feature, modality if modality is not None else getattr(feature, "modality", "image")
                )

    def _attach_feature_embeddings(self, req_state, modality: str, embeddings, deepstack=()) -> None:
        """Split and retain per-feature encoder rows and auxiliary layers when split lengths are known."""
        features = _modality_features(req_state, modality)
        if not features:
            return
        if len(features) == 1:
            lengths = [len(embeddings)]
        elif all(getattr(f, "placeholder_range", None) is not None for f in features):
            lengths = [f.placeholder_range.length for f in features]
        elif all(f.grid_thw is not None for f in features):
            merge = self.vision_spatial_merge_size() ** 2
            lengths = [int(np.prod(f.grid_thw)) // merge for f in features]
        else:
            return
        if sum(lengths) != len(embeddings):
            return
        grid_attr = "image_grid_thw" if modality == "image" else "video_grid_thw"
        req_grid = getattr(req_state, grid_attr, None) if len(features) == 1 else None
        offset = 0
        for feature, length in zip(features, lengths, strict=True):
            feat_embeds = embeddings[offset : offset + length]
            feat_deepstack = tuple(layer[offset : offset + length] for layer in deepstack)
            raw_grid = feature.grid_thw if feature.grid_thw is not None else req_grid
            self._set_feature_cache_state(
                feature, feat_embeds, feat_deepstack, raw_grid, store_in_cache=True, modality=modality
            )
            offset += length

    def _feature_embeddings(self, req_state, modality: str):
        """Consume request-owned cached feature embeddings across turns."""
        features = _modality_features(req_state, modality)
        if not features or not all(f.has_cached_embeddings for f in features):
            return None
        for feature in features:
            self._validate_cached_feature(feature)
        embeddings = [f.cached_embeddings for f in features]
        return embeddings[0] if len(embeddings) == 1 else jnp.concatenate(embeddings, axis=0)

    def _validate_cached_feature(self, feature) -> None:
        """Reject retained feature rows from another model version or grid layout."""
        identity = self._vision_cache_identity()
        if getattr(feature, "_esurge_vision_cache_identity", identity) != identity:
            raise ValueError("Cached vision embeddings belong to an earlier model; resubmit the raw media.")
        cached_grid = getattr(feature, "_esurge_vision_grid_thw", None)
        if feature.grid_thw is not None and cached_grid is not None and not _grids_equal(feature.grid_thw, cached_grid):
            raise ValueError("Cached vision embeddings have a different grid; resubmit the raw media.")

    def _mixed_feature_embeddings(self, features, modality: str, encode_fn: typing.Callable):
        """Assemble cached-only and raw media of one modality in feature order."""
        rows, layers, grids = [], [], []
        expected_layers = self._expected_deepstack_layers()
        self._hydrate_modality_features(features, modality)
        for feature in features:
            grid = _normalize_grid(_feature_grid(feature))
            if feature.pixel_values is None:
                self._validate_cached_feature(feature)
                embeddings = feature.cached_embeddings
                if embeddings is None:
                    raise ValueError(f"Missing raw {modality} data and cached embeddings.")
                deepstack = getattr(feature, "_esurge_deepstack_embeddings", ())
            else:
                embeddings, deepstack = self._encode_visual(encode_fn, feature.pixel_values, grid, modality)
            if len(deepstack) != expected_layers or any(layer.shape != embeddings.shape for layer in deepstack):
                raise ValueError(
                    f"Cached {modality} embeddings are missing DeepStack residuals; resubmit the raw media."
                )
            rows.append(embeddings)
            layers.append(deepstack)
            grids.append(grid)
        if any(g is not None for g in grids) and not all(g is not None for g in grids):
            raise ValueError(f"Missing grid metadata for cached {modality} embeddings; resubmit the raw media.")
        for feature, embeddings, deepstack, grid in zip(features, rows, layers, grids, strict=True):
            self._set_feature_cache_state(feature, embeddings, deepstack, grid, store_in_cache=True, modality=modality)
        return (
            jnp.concatenate(rows, axis=0),
            tuple(jnp.concatenate([value[i] for value in layers], axis=0) for i in range(expected_layers)),
            _concat_grids(grids) if grids[0] is not None else None,
        )

    def _accepts_deepstack(self, modality: str) -> bool:
        model = self.model_getter()
        owner = getattr(model, "base_model", None)
        fn = getattr(owner, "compute_embedding_with_info", None)
        if not callable(fn):
            fn = getattr(model, "compute_embedding_with_info", None)
        return _declares_parameter(fn, f"deepstack_{modality}_embeds")

    def _feature_deepstack(self, req_state, modality: str):
        layers = [getattr(f, "_esurge_deepstack_embeddings", ()) for f in _modality_features(req_state, modality)]
        expected = self._expected_deepstack_layers()
        if not layers or any(len(value) != expected for value in layers):
            raise ValueError(f"Cached {modality} embeddings are missing DeepStack residuals; resubmit the raw media.")
        return tuple(jnp.concatenate(tuple(value[i] for value in layers), axis=0) for i in range(expected))

    def _can_rebuild_from_cached_features(self, req_state: CachedRequestState) -> bool:
        """Return whether every present modality can rebuild prefill embeddings solely from ``mm_features``."""
        model = self.model_getter()
        embed_fn = getattr(getattr(model, "base_model", model), "compute_embedding", None)
        expected_ds = self._expected_deepstack_layers()
        identity = self._vision_cache_identity()
        has_any = False
        for modality, pixel_name, grid_name in _MODALITIES:
            pixels, features = getattr(req_state, pixel_name, None), _modality_features(req_state, modality)
            if pixels is None and not features:
                continue
            has_any = True
            if (
                not features
                or (expected_ds > 0 and not self._accepts_deepstack(modality))
                or _resolve_embed_param(embed_fn, modality) is None
            ):
                return False
            req_grid = getattr(req_state, grid_name, None)
            if any(
                not getattr(feat, "has_cached_embeddings", False)
                or getattr(feat, "_esurge_vision_cache_identity", identity) != identity
                or (expected_ds > 0 and len(getattr(feat, "_esurge_deepstack_embeddings", ())) != expected_ds)
                or (req_grid is not None and _feature_grid(feat) is None)
                for feat in features
            ):
                return False
        return has_any

    def eager_vision_embed_kwargs(self, req_state: CachedRequestState) -> dict[str, typing.Any] | None:
        """Reuse or encode vision outputs through declared embedding inputs, including DeepStack residuals."""
        model = self.model_getter()
        embed_fn = getattr(getattr(model, "base_model", model), "compute_embedding", None)
        result: dict[str, typing.Any] = {}
        for modality, pixel_name, grid_name in _MODALITIES:
            pixels = getattr(req_state, pixel_name, None)
            features = _modality_features(req_state, modality)
            if pixels is None and not features:
                continue
            if self.uses_deepstack_visuals() and not self._accepts_deepstack(modality):
                continue
            parameter = _resolve_embed_param(embed_fn, modality)
            if parameter is None:
                continue
            self._hydrate_modality_features(features, modality)
            grid = getattr(req_state, grid_name, None)
            feature_grids = [_feature_grid(f) for f in features]
            all_feature_grids = bool(feature_grids) and all(g is not None for g in feature_grids)
            if grid is None and all_feature_grids:
                grid = _concat_grids(feature_grids)
            mixed_features = (
                features
                and any(f.pixel_values is not None for f in features)
                and (pixels is None or any(f.pixel_values is None for f in features))
            )
            if mixed_features:
                encode_fn = getattr(model, f"get_{modality}_features", None)
                if not callable(encode_fn):
                    continue
                embeddings, deepstack, grid = self._mixed_feature_embeddings(features, modality, encode_fn)
            elif pixels is None:
                embeddings = self._feature_embeddings(req_state, modality)
                if embeddings is None:
                    raise ValueError(f"Missing raw {modality} data and cached embeddings.")
                deepstack = self._feature_deepstack(req_state, modality) if self.uses_deepstack_visuals() else ()
            else:
                embeddings, deepstack = None, ()
                if features and all(
                    f.pixel_values is None and getattr(f, "has_cached_embeddings", False) for f in features
                ):
                    try:
                        cand_embeds = self._feature_embeddings(req_state, modality)
                        cand_deepstack = (
                            self._feature_deepstack(req_state, modality) if self.uses_deepstack_visuals() else ()
                        )
                    except ValueError:
                        cand_embeds, cand_deepstack = None, ()
                    if cand_embeds is not None and (
                        grid is None or not all_feature_grids or _grids_equal(grid, _concat_grids(feature_grids))
                    ):
                        embeddings, deepstack = cand_embeds, cand_deepstack
                if embeddings is None:
                    if self.vision_cache is None:
                        continue
                    encode_fn = getattr(model, f"get_{modality}_features", None)
                    if not callable(encode_fn):
                        continue
                    embeddings, deepstack = self._encode_visual(encode_fn, pixels, grid, modality)
                    if deepstack and not self._accepts_deepstack(modality):
                        continue
                    self._attach_feature_embeddings(req_state, modality, embeddings, deepstack)
            if deepstack:
                result[f"deepstack_{modality}_embeds"] = list(deepstack)
            result[parameter] = embeddings
            if grid is not None:
                result[grid_name] = grid
            if pixels is not None:
                result[pixel_name] = pixels
        return result or None

    def reset_cpu_buffers(self) -> None:
        """Drop cached host-side scratch buffers."""
        self.cpu_buffers = {}

    def get_cpu_buffers(
        self,
        *,
        num_tokens_static: int,
        uses_mrope_model: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, list[np.ndarray] | None]:
        """Get or allocate cleared CPU scratch buffers for VLM prefill overrides."""
        num_tokens_static = int(num_tokens_static)
        cached = self.cpu_buffers.get(num_tokens_static)
        if cached is None:
            model = self.model_getter()
            hidden_size = int(getattr(model.config.get_text_config(), "hidden_size", 0) or 1)
            mrope = np.zeros((3, num_tokens_static), dtype=np.int32) if uses_mrope_model else None
            ds_layers = self._expected_deepstack_layers() if uses_mrope_model else 0
            cached = (
                np.zeros((num_tokens_static, hidden_size), dtype=prefill_embeds_dtype(model)),
                np.zeros((num_tokens_static,), dtype=bool),
                mrope,
                np.zeros((num_tokens_static,), dtype=bool) if ds_layers else None,
                [np.zeros((num_tokens_static, hidden_size), dtype=np.float16) for _ in range(ds_layers)]
                if ds_layers
                else None,
            )
            self.cpu_buffers[num_tokens_static] = cached
        _, mask, mrope, visual_mask, _ = cached
        mask.fill(False)
        if mrope is not None:
            mrope.fill(0)
        if visual_mask is not None:
            visual_mask.fill(False)
        return cached

    def pack_window_buffers(self, **kwargs) -> None:
        """Populate host VLM embedding, mRoPE, and DeepStack buffers for a scheduled window."""
        kwargs.setdefault("precompute_fn", self.precompute_prefill)
        if kwargs["precompute_fn"] is None:
            kwargs["precompute_fn"] = self.precompute_prefill
        pack_vlm_window_buffers(**kwargs)

    @staticmethod
    def static_grid_thw(grid: np.ndarray | jax.Array | tuple | list | None) -> tuple[tuple[int, int, int], ...] | None:
        """Convert a processor grid into a hashable static JIT argument."""
        arr = _normalize_grid(grid, dtype=np.int64)
        if arr is None or arr.size == 0 or arr.ndim != 2 or arr.shape[-1] != 3:
            return None
        return tuple(tuple(int(v) for v in row) for row in arr.tolist())

    @staticmethod
    def max_grid_size(grid: tuple[tuple[int, int, int], ...] | None) -> int | None:
        """Return the static max spatial grid size used by Qwen-style vision towers."""
        return None if not grid else max(max(int(row[1]), int(row[2])) for row in grid)

    @staticmethod
    def block_tree_until_ready(value: typing.Any) -> None:
        """Block until every device-array leaf in ``value`` is ready."""
        for leaf in jax.tree_util.tree_leaves(value):
            if hasattr(leaf, "block_until_ready"):
                leaf.block_until_ready()

    def uses_deepstack_visuals(self) -> bool:
        """Return whether the model's vision config declares deepstack visual layers."""
        return bool(getattr(self._vision_config(), "deepstack_visual_indexes", None))

    def vision_patch_input_dim(self) -> int | None:
        """Return the flattened per-patch input dim, or ``None`` when unknown."""
        vision_config = self._vision_config()
        if vision_config is None:
            return None
        try:
            return (
                int(vision_config.in_channels)
                * int(vision_config.temporal_patch_size)
                * int(vision_config.patch_size) ** 2
            )
        except (TypeError, ValueError, AttributeError):
            return None

    def vision_spatial_merge_size(self) -> int:
        """Return the vision tower's spatial merge size (>= 1)."""
        try:
            return max(1, int(getattr(self._vision_config(), "spatial_merge_size", 1) or 1))
        except (TypeError, ValueError):
            return 1

    def vision_dtype(self) -> jnp.dtype:
        """Return the dtype expected by the vision tower for pixel inputs."""
        model = self.model_getter()
        base_model = getattr(model, "base_model", model)
        visual = getattr(base_model, "visual", getattr(model, "visual", None))
        dtype = (
            visual.get_dtype()
            if visual is not None and callable(getattr(visual, "get_dtype", None))
            else getattr(model, "dtype", jnp.bfloat16)
        )
        try:
            return jnp.dtype(dtype)
        except TypeError:
            return jnp.bfloat16

    def vision_grid_for_patch_bucket(self, raw_patches: int) -> tuple[int, tuple[int, int, int]]:
        """Round ``raw_patches`` up to a merge-aligned count and derive a grid."""
        spatial_merge = self.vision_spatial_merge_size()
        merge_unit = spatial_merge * spatial_merge
        raw_patches = max(merge_unit, int(raw_patches))
        if raw_patches % merge_unit:
            raw_patches = ((raw_patches + merge_unit - 1) // merge_unit) * merge_unit
        merged_tokens = max(1, raw_patches // merge_unit)
        h_merged = max(1, int(np.sqrt(merged_tokens)))
        while h_merged > 1 and merged_tokens % h_merged:
            h_merged -= 1
        return raw_patches, (1, h_merged * spatial_merge, max(1, merged_tokens // h_merged) * spatial_merge)

    def vision_patch_buckets_for_compile(self, *, max_num_batched_tokens: int | None) -> list[int]:
        """Derive raw patch-count buckets to precompile the vision tower for."""
        if self.vision_patch_buckets is not None:
            return sorted({max(1, int(bucket)) for bucket in self.vision_patch_buckets})
        merge_unit = self.vision_spatial_merge_size() ** 2
        token_budget = max(1, int(max_num_batched_tokens or self.max_num_batched_tokens or self.max_num_tokens))
        max_patches = max(16, token_budget * merge_unit)
        max_shift = max(4, (max_patches - 1).bit_length())
        return [1 << shift for shift in range(4, max_shift + 1)]

    def get_image_features_jit(self) -> typing.Callable:
        """Return (building if needed) the weight-safe image-features JIT closure."""
        return _get_modality_features_jit(self, "image")

    def get_video_features_jit(self) -> typing.Callable:
        """Return (building if needed) the weight-safe video-features JIT closure."""
        return _get_modality_features_jit(self, "video")

    def compute_embedding_with_info_single_pass(
        self,
        input_ids: jax.Array,
        embed_kwargs: dict[str, typing.Any],
    ) -> tuple[jax.Array, typing.Any]:
        """Compute VLM embeddings while avoiding wrapper-level duplicate vision work."""
        model = self.model_getter()
        base_model = getattr(model, "base_model", None)
        base_fn = getattr(base_model, "compute_embedding_with_info", None) if base_model is not None else None
        if callable(base_fn):
            try:
                return base_fn(input_ids, **embed_kwargs)
            except TypeError:
                pass
        return model.compute_embedding_with_info(input_ids, **embed_kwargs)

    def compiled_vision_embed_kwargs(self, req_state: CachedRequestState) -> dict[str, typing.Any] | None:
        """Build embed kwargs from the compiled vision path, or ``None`` to fall back to eager."""
        model = self.model_getter()
        if not self.compile_vision_encoder or self.vision_jit_disabled or model is None:
            return None
        if int(getattr(self.metadata, "data_parallel_size", 1) or 1) > 1:
            return None
        for feature in getattr(req_state, "mm_features", ()):
            pixels = req_state.pixel_values if feature.modality == "image" else req_state.pixel_values_videos
            if pixels is None or feature.pixel_values is None:
                return None

        embed_fn = getattr(getattr(model, "base_model", None) or model, "compute_embedding", None)
        uses_deepstack = self.uses_deepstack_visuals()
        for modality, pixel_name, _ in _MODALITIES:
            if getattr(req_state, pixel_name, None) is not None:
                if not _declares_parameter(embed_fn, f"{modality}_embeds"):
                    return None
                if uses_deepstack and not self._accepts_deepstack(modality):
                    return None

        embed_kwargs: dict[str, typing.Any] = {}
        try:
            for modality, pixel_name, grid_name in _MODALITIES:
                pixels = getattr(req_state, pixel_name, None)
                if pixels is None:
                    continue
                raw_grid = getattr(req_state, grid_name, None)
                static_grid = self.static_grid_thw(raw_grid)
                if static_grid is None:
                    return None
                jit_fn = self.get_image_features_jit() if modality == "image" else self.get_video_features_jit()
                embeds, deepstack = self._encoded_vision_features(
                    pixels,
                    raw_grid,
                    modality=modality,
                    encode=lambda fn=jit_fn, pv=pixels, g=static_grid, m=modality: fn(
                        jnp.asarray(pv),
                        **{f"{m}_grid_thw": g, f"{m}_max_grid_size": self.max_grid_size(g)},
                    ),
                )
                if deepstack:
                    if not self._accepts_deepstack(modality):
                        return None
                    embed_kwargs[f"deepstack_{modality}_embeds"] = list(deepstack)
                self._attach_feature_embeddings(req_state, modality, embeds, deepstack)
                embed_kwargs[f"{modality}_embeds"] = embeds
                embed_kwargs[grid_name] = static_grid
        except Exception as exc:
            self.vision_jit_disabled = True
            logger.warning("VLM vision JIT helper failed; falling back to eager vision precompute: %s", exc)
            return None
        return embed_kwargs or None

    def compute_prefill_with_compiled_vision(
        self,
        req_state: CachedRequestState,
        input_ids: jax.Array,
        attention_mask: jax.Array,
    ) -> tuple[jax.Array, typing.Any] | None:
        """Run the prefill embedding pass with compiled vision features when usable."""
        vision_kwargs = self.compiled_vision_embed_kwargs(req_state)
        if vision_kwargs is None:
            return None
        return self.compute_embedding_with_info_single_pass(
            input_ids, {"attention_mask": attention_mask, **vision_kwargs}
        )

    def precompile_vision_helpers(self, *, max_num_batched_tokens: int | None) -> None:
        """Precompile the bucketed image-features JIT closure across derived patch buckets."""
        model = self.model_getter()
        if (
            not self.compile_vision_encoder
            or self.vision_jit_disabled
            or model is None
            or not callable(getattr(model, "get_image_features", None))
            or int(getattr(self.metadata, "data_parallel_size", 1) or 1) > 1
        ):
            return
        patch_input_dim = self.vision_patch_input_dim()
        buckets = (
            self.vision_patch_buckets_for_compile(max_num_batched_tokens=max_num_batched_tokens)
            if patch_input_dim is not None
            else []
        )
        if patch_input_dim is None or not buckets:
            return

        image_features = self.get_image_features_jit()
        dtype = self.vision_dtype()
        logger.info("Precompiling VLM vision feature buckets: %s raw patches", buckets)
        for bucket in buckets:
            raw_patches, grid = self.vision_grid_for_patch_bucket(bucket)
            try:
                out = image_features(
                    jnp.ones((raw_patches, patch_input_dim), dtype=dtype),
                    image_grid_thw=(grid,),
                    image_max_grid_size=self.max_grid_size((grid,)),
                )
                self.block_tree_until_ready(out)
            except Exception as exc:
                self.vision_jit_disabled = True
                logger.warning(
                    "VLM vision JIT precompile failed at raw_patches=%d; falling back to eager vision precompute: %s",
                    raw_patches,
                    exc,
                )
                return
        logger.info("VLM vision feature precompilation finished")

    def _token_type_encoder_cache(self, feature, encode: typing.Callable):
        """Provide prompt-independent aligner rows with weight-version and content-safe reuse."""
        identity = self._vision_cache_identity()
        modality = getattr(feature, "modality", "image")
        self._hydrate_feature_from_vision_cache(feature, modality)
        grid = _feature_grid(feature)
        if feature.pixel_values is None:
            self._validate_cached_feature(feature)
            embeddings = feature.cached_embeddings
            if embeddings is None:
                raise ValueError("Image feature has neither cached encoder rows nor raw pixels.")
        else:
            embeddings, _ = self._encoded_vision_features(
                feature.pixel_values, grid, modality=modality, encode=lambda: (encode(), ())
            )
        embeddings = _to_host_array(embeddings)
        embeddings = embeddings.reshape(-1, embeddings.shape[-1])
        self._set_feature_cache_state(
            feature, embeddings, None, grid, identity=identity, store_in_cache=True, modality=modality
        )
        return embeddings

    def _precompute_token_type_prefill(self, req_state: CachedRequestState) -> None:
        """Prepare model-specific token-type image prefill via ``esurge_compute_prefill_embeddings``."""
        model = self.model_getter()
        compute_prefill_embeddings = getattr(type(model), "esurge_compute_prefill_embeddings", None)
        if compute_prefill_embeddings is None:
            raise RuntimeError("The model requires token-type prefill but declares no eSurge prefill hook.")
        features = list(req_state.mm_features)
        if not features:
            req_state._vision_processed = True
            return
        kwargs = (
            {"encoder_cache_provider": self._token_type_encoder_cache}
            if _declares_parameter(compute_prefill_embeddings, "encoder_cache_provider")
            else {}
        )
        try:
            self._hydrate_modality_features(features)
            embeds, types = compute_prefill_embeddings(model, req_state.prompt_token_ids, features, **kwargs)
        except Exception as exc:
            logger.error("Image encode failed for req_id=%s: %s", req_state.req_id, exc)
            raise RuntimeError(f"Image encode failed for req_id={req_state.req_id}: {exc}") from exc
        req_state.prefill_inputs_embeds = embeds
        req_state.token_types = types
        req_state._vision_processed = True

    def precompute_prefill(self, req_state: CachedRequestState) -> None:
        """Precompute prompt embeddings and optional mRoPE/DeepStack host arrays for a VLM request."""
        if req_state.vision_processed:
            return
        if model_needs_token_types(self.model_getter()):
            self._precompute_token_type_prefill(req_state)
            return

        uses_mrope = model_uses_mrope(self.model_getter())
        if (
            req_state.pixel_values is None
            and req_state.pixel_values_videos is None
            and not getattr(req_state, "mm_features", ())
        ):
            req_state._vision_processed = True
            return

        if req_state.prefill_inputs_embeds is not None and (
            not uses_mrope or req_state.prefill_position_ids is not None
        ):
            self._finish_prefill_vision(req_state)
            return

        input_ids = jnp.asarray(np.asarray(req_state.prompt_token_ids, dtype=np.int32)[None, :], dtype=jnp.int32)
        attention_mask = jnp.ones(input_ids.shape, dtype=jnp.int32)

        try:
            embed_kwargs: dict[str, typing.Any] = {"attention_mask": attention_mask}
            for _, pixel_name, grid_name in _MODALITIES:
                pixels = getattr(req_state, pixel_name, None)
                if pixels is not None:
                    embed_kwargs[pixel_name] = pixels
                    grid = getattr(req_state, grid_name, None)
                    if grid is not None:
                        embed_kwargs[grid_name] = grid

            compiled_result = self.compute_prefill_with_compiled_vision(
                req_state=req_state, input_ids=input_ids, attention_mask=attention_mask
            )
            if compiled_result is None:
                cached_vision_kwargs = self.eager_vision_embed_kwargs(req_state)
                if cached_vision_kwargs is not None:
                    embed_kwargs.update(cached_vision_kwargs)
                for modality, pixel_name, _ in _MODALITIES:
                    features = _modality_features(req_state, modality)
                    if not features:
                        continue
                    has_precomputed = f"{modality}_embeds" in embed_kwargs or f"{modality}_features" in embed_kwargs
                    has_raw_pixels = embed_kwargs.get(pixel_name) is not None
                    if not has_precomputed and (
                        not has_raw_pixels or any(getattr(f, "pixel_values", None) is None for f in features)
                    ):
                        raise ValueError(f"This model needs raw {modality} media to rebuild vision embeddings.")
                if (
                    cached_vision_kwargs is None
                    and req_state.pixel_values is None
                    and req_state.pixel_values_videos is None
                ):
                    raise ValueError("This model needs raw media to rebuild vision embeddings.")
                inputs_embeds, info = self.compute_embedding_with_info_single_pass(input_ids, embed_kwargs)
            else:
                inputs_embeds, info = compiled_result
        except Exception as exc:
            logger.error(
                "VLM vision encode failed for req_id=%s; rejecting request to avoid serving garbage output. Error: %s",
                req_state.req_id,
                exc,
            )
            raise RuntimeError(f"VLM vision encode failed for req_id={req_state.req_id}: {exc}") from exc

        req_state.prefill_inputs_embeds = _to_host_array(inputs_embeds)[0]
        if (pos := getattr(info, "position_ids", None)) is not None:
            pos_h = _to_host_array(pos)
            req_state.prefill_position_ids = (pos_h[:, 0, :] if pos_h.ndim == 3 else pos_h).astype(np.int32, copy=False)
        if (deltas := getattr(info, "rope_deltas", None)) is not None:
            req_state.prefill_rope_deltas = _to_host_array(deltas).astype(np.int32, copy=False)
        if (vmask := getattr(info, "visual_pos_masks", None)) is not None:
            mask_h = _to_host_array(vmask)
            req_state.prefill_visual_pos_masks = (mask_h[0] if mask_h.ndim == 2 else mask_h).astype(bool, copy=False)
        if (ds := getattr(info, "deepstack_visual_embeds", None)) is not None:
            req_state.prefill_deepstack_visual_embeds = [_to_host_array(arr) for arr in ds]

        self._finish_prefill_vision(req_state)
