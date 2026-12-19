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

"""KV-cache allocation and prefix caching binding over surgecore's Rust ``KvCore``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..logger import logger
from ..multimodal.types import compute_content_hash
from .interface import CacheGroupSpec, ChunkedLocalAttentionSpec, FullAttentionSpec, SlidingWindowSpec

_KIND = {FullAttentionSpec: 0, SlidingWindowSpec: 1, ChunkedLocalAttentionSpec: 2}

EngineRequest = Any


def _hash_media_payload(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return compute_content_hash(np.asarray(value))
        except (TypeError, ValueError):
            return tuple(_hash_media_payload(item) for item in value)
    return compute_content_hash(value)


def _fallback_multimodal_nonce(request: EngineRequest) -> tuple[Any, ...]:
    return ("multimodal-nonce", str(getattr(request, "request_id", "")), id(request))


def request_page_hash_extra_keys(request: EngineRequest) -> tuple[Any, ...] | None:
    """Return deterministic multimodal identity keys mixed into prefix-cache page hashes."""
    if not getattr(request, "has_vision", False):
        return None
    mm_features = getattr(request, "mm_features", None)
    try:
        if mm_features:
            feature_keys: list[tuple[Any, ...]] = []
            for feat in mm_features:
                modality = str(getattr(feat, "modality", "mm"))
                mm_hash = str(getattr(feat, "mm_hash", ""))
                if not mm_hash:
                    pix, grid = getattr(feat, "pixel_values", None), getattr(feat, "grid_thw", None)
                    if pix is None and grid is None:
                        return _fallback_multimodal_nonce(request)
                    mm_hash = repr((_hash_media_payload(pix), _hash_media_payload(grid)))
                feature_keys.append((modality, mm_hash))
            return tuple(feature_keys)

        raw_keys = tuple(
            (name, _hash_media_payload(val))
            for name in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
            if (val := getattr(request, name, None)) is not None
        )
        return raw_keys or _fallback_multimodal_nonce(request)
    except Exception:
        return _fallback_multimodal_nonce(request)


def page_hash_extra_key(request: EngineRequest) -> int:
    """128-bit multimodal salt mixed into page hashes (0 for text-only requests)."""
    keys = request_page_hash_extra_keys(request)
    if keys is None:
        return 0
    return int.from_bytes(hashlib.blake2b(repr(keys).encode(), digest_size=16).digest(), "little") or 1


@dataclass
class CachePages:
    """Page IDs per KV cache group (null page = 0)."""

    pages: tuple[list[int], ...]

    def get_page_ids(self) -> tuple[list[int], ...]:
        return tuple(list(group) for group in self.pages)

    def new_empty(self) -> CachePages:
        return CachePages(tuple([] for _ in self.pages))


class _PagePoolView:
    """Read-only view exposing pool counters from ``surgecore.KvCore``."""

    __slots__ = ("_core",)

    def __init__(self, core: Any) -> None:
        self._core = core

    @property
    def num_pages(self) -> int:
        return self._core.num_pages

    def get_num_free_pages(self) -> int:
        return self._core.num_free

    def get_usage(self) -> float:
        return self._core.usage


class CacheManager:
    """KV page allocation and prefix caching backed by ``surgecore.KvCore``."""

    def __init__(
        self,
        num_pages: int,
        kv_cache_groups: list[CacheGroupSpec],
        max_model_len: int,
        enable_caching: bool = True,
        use_eagle: bool = False,
    ) -> None:
        from surgecore import KvCore

        if not isinstance(num_pages, int) or num_pages <= 0:
            raise ValueError("num_pages must be a positive integer")
        self.num_pages = num_pages
        self.kv_cache_groups = kv_cache_groups
        self.max_model_len = max_model_len
        self.enable_caching = bool(enable_caching) and len(kv_cache_groups) > 0
        self.use_eagle = use_eagle
        self.page_size: int | None = kv_cache_groups[0].kv_cache_spec.page_size if self.enable_caching else None
        self.num_kv_cache_groups = len(kv_cache_groups)

        types: dict[str, int] = {}
        groups = []
        for group in kv_cache_groups:
            spec = group.kv_cache_spec
            kind = _KIND[type(spec)]
            window = (0, getattr(spec, "sliding_window", 0), getattr(spec, "attention_chunk_size", 0))[kind]
            groups.append((kind, int(spec.page_size), int(window), types.setdefault(spec.type_id, len(types))))

        full_idx = [i for i, g in enumerate(groups) if g[0] == 0]
        other_idx = [i for i, g in enumerate(groups) if g[0] != 0]
        self._hybrid_sliding_eagle = (
            bool(use_eagle)
            and self.enable_caching
            and len(groups) > 1
            and bool(full_idx)
            and bool(other_idx)
            and len({groups[i][3] for i in full_idx}) == 1
            and len({groups[i][3] for i in other_idx}) == 1
            and (max(full_idx) < min(other_idx) or max(other_idx) < min(full_idx))
            and groups[other_idx[0]][0] == 1
        )
        self._core = KvCore(
            num_pages=num_pages,
            groups=groups,
            max_model_len=int(max_model_len),
            caching=self.enable_caching,
            eagle=False if self._hybrid_sliding_eagle else bool(use_eagle),
        )
        self._slots: dict[str, int] = {}
        self.page_pool = _PagePoolView(self._core)

    @property
    def usage(self) -> float:
        return self._core.usage

    @property
    def num_cached_pages(self) -> int:
        return self._core.num_cached

    @property
    def tracked_request_ids(self) -> frozenset[str]:
        return frozenset(self._slots)

    def _slot(self, request: EngineRequest) -> int:
        slot = self._slots.get(request.request_id)
        if slot is None:
            slot = self._slots[request.request_id] = self._core.open(page_hash_extra_key(request))
        return slot

    def _expected_num_keys(self, request: EngineRequest) -> int:
        return len(request.all_token_ids) // self.page_size if self.page_size else 0

    def _tokens_if_unkeyed(self, slot: int | None, request: EngineRequest) -> list[int] | None:
        if slot is None:
            return request.all_token_ids[:]
        known = self._core.num_keys(slot)
        return request.all_token_ids[:] if (known == 0 or known < self._expected_num_keys(request)) else None

    def _prepare_slot_and_tokens(self, request: EngineRequest) -> tuple[int, list[int] | None]:
        slot = self._slot(request)
        tokens = self._tokens_if_unkeyed(slot, request)
        if tokens is not None and self._core.num_keys(slot) > 0 and self._core.forget_keys(slot):
            self._slots.pop(request.request_id, None)
            slot = self._slot(request)
        return slot, tokens

    @staticmethod
    def _no_hit(request: EngineRequest) -> bool:
        return request.sampling_params is not None and request.sampling_params.prompt_logprobs is not None

    def get_computed_pages(
        self,
        request: EngineRequest,
        *,
        dp_shard_hint: int | None = None,
        data_parallel_size: int | None = None,
        max_cache_hit_tokens: int | None = None,
    ) -> tuple[CachePages, int]:
        """Look up longest prefix hit and record page keys for ``request``."""
        if not self.enable_caching:
            return self.create_empty_page_list(), 0
        slot, tokens_arg = self._prepare_slot_and_tokens(request)
        max_len = request.num_tokens - 1
        if max_cache_hit_tokens is not None:
            max_len = min(max_len, int(max_cache_hit_tokens))
        hint = None if dp_shard_hint is None else int(dp_shard_hint)
        dp = None if data_parallel_size is None else int(data_parallel_size)
        no_hit = self._no_hit(request)
        pages, tokens = self._core.lookup(slot, tokens_arg, no_hit, max_len, hint, dp)
        if self._hybrid_sliding_eagle and not no_hit and tokens > 0:
            reserved_max = tokens - int(self.page_size or 0)
            if reserved_max <= 0:
                return self.create_empty_page_list(), 0
            pages, tokens = self._core.lookup(slot, None, False, reserved_max, hint, dp)
        return CachePages(tuple(pages)), tokens

    def request_page_hashes(self, request: EngineRequest) -> list[int]:
        """Return chained 128-bit full-page keys for ``request``."""
        if not self.enable_caching:
            raise AssertionError("page keys need prefix caching")
        slot, tokens_arg = self._prepare_slot_and_tokens(request)
        return self._core.keys(slot, tokens_arg)

    def probe_num_computed_tokens(self, request: EngineRequest) -> int:
        """Read-only prefix probe returning cached token count without mutating slot state."""
        if not self.enable_caching or self._no_hit(request):
            return 0
        slot = self._slots.get(request.request_id)
        tokens = self._tokens_if_unkeyed(slot, request)
        probe_slot = None if (slot is not None and tokens is not None and self._core.num_keys(slot) > 0) else slot
        extra = page_hash_extra_key(request)
        hit_tokens = int(self._core.probe(probe_slot, tokens, extra, request.num_tokens - 1))
        if self._hybrid_sliding_eagle and hit_tokens > 0:
            reserved_max = hit_tokens - int(self.page_size or 0)
            if reserved_max <= 0:
                return 0
            hit_tokens = int(self._core.probe(probe_slot, tokens, extra, reserved_max))
        return hit_tokens

    def allocate_slots(
        self,
        request: EngineRequest,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_pages: CachePages | None = None,
        num_lookahead_tokens: int = 0,
        dp_shard_hint: int | None = None,
        data_parallel_size: int | None = None,
    ) -> CachePages | None:
        """Transactionally attach prefix hits and allocate pages for ``num_new_tokens``."""
        if num_new_tokens == 0:
            raise ValueError("num_new_tokens must be greater than 0")
        hits = None if new_computed_pages is None else list(new_computed_pages.pages)
        pages = self._core.allocate(
            self._slot(request),
            int(request.num_computed_tokens),
            int(num_new_tokens),
            int(num_new_computed_tokens),
            hits,
            int(num_lookahead_tokens),
            None if dp_shard_hint is None else int(dp_shard_hint),
            None if data_parallel_size is None else int(data_parallel_size),
        )
        return None if pages is None else CachePages(tuple(pages))

    def get_num_pages_needed(
        self,
        request: EngineRequest,
        num_tokens: int,
        new_computed_pages: CachePages | None = None,
        *,
        max_chunk_tokens: int | None = None,
    ) -> int:
        """Estimate free pages still required to hold ``num_tokens`` slots."""
        hits = None if new_computed_pages is None else list(new_computed_pages.pages)
        return self._core.needed(
            self._slots.get(request.request_id),
            min(int(num_tokens), self.max_model_len),
            hits,
            None if max_chunk_tokens is None else int(max_chunk_tokens),
        )

    def free(self, request: EngineRequest) -> None:
        """Free all pages held by ``request``."""
        slot = self._slots.get(request.request_id)
        if slot is not None and self._core.free(slot):
            del self._slots[request.request_id]

    def free_page_hashes(self, request: EngineRequest) -> None:
        """Drop stored page keys for ``request``."""
        slot = self._slots.get(request.request_id)
        if slot is not None and self._core.forget_keys(slot):
            del self._slots[request.request_id]

    def release_tail(self, request: EngineRequest, keep_tokens: int) -> int:
        """Release unpublished tail pages past ``keep_tokens``; returns freed count."""
        slot = self._slots.get(request.request_id)
        return 0 if slot is None else self._core.release_tail(slot, int(keep_tokens))

    def reset_prefix_cache(self) -> bool:
        """Forget all published prefix entries; returns False if non-null pages are still in use."""
        if not self._core.reset():
            logger.warning("Failed to reset prefix cache because some pages are not freed yet")
            return False
        logger.info("Successfully reset prefix cache")
        return True

    def get_num_common_prefix_pages(self, request: EngineRequest, num_scheduled_requests: int) -> list[int]:
        return list(self._core.common_prefix(self._slots.get(request.request_id), int(num_scheduled_requests)))

    def get_page_ids(self, request_id: str) -> tuple[list[int], ...]:
        slot = self._slots.get(request_id)
        if slot is None:
            return tuple([] for _ in range(self.num_kv_cache_groups))
        return tuple(self._core.page_ids(slot))

    def cache_pages(self, request: EngineRequest, num_computed_tokens: int) -> None:
        """Publish full pages covered by the first ``num_computed_tokens`` into the prefix cache."""
        if not self.enable_caching:
            return
        slot = self._slots.get(request.request_id)
        if slot is None:
            raise KeyError(request.request_id)
        n = int(num_computed_tokens)
        page_ids = self._core.page_ids(slot)
        if page_ids and self.kv_cache_groups:
            n = min(
                n,
                min(
                    len(gp) * int(grp.kv_cache_spec.page_size)
                    for gp, grp in zip(page_ids, self.kv_cache_groups, strict=True)
                ),
            )
        if (needed := self._core.publish(slot, n)) is not None:
            lo, hi = needed
            self._core.publish(slot, n, request.all_token_ids[lo:hi], lo)

    def create_empty_page_list(self) -> CachePages:
        return CachePages(tuple([] for _ in range(self.num_kv_cache_groups)))
