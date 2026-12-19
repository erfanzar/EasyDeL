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

"""Unified builder for transformer, ragged/paged, and recurrent runtime cache metadata."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import numpy as np

from .ragged_page import RaggedPagesCacheConfig, RaggedPagesMetadata
from .recurrent import RecurrentMetadata
from .transformer import TransformerMetadata


class AttentionMetadataBuilder:
    """Factory for runtime attention metadata across transformer, paged, and recurrent caches."""

    _RAGGED_MECH_PREFIXES: tp.ClassVar[tuple[str, ...]] = (
        "ragged_page_attention",
        "multi_latent_ragged_page_attention",
    )
    _RAGGED_MECH_EXACT: tp.ClassVar[set[str]] = {
        "ragged_page_attention_v2",
        "ragged_page_attention_v3",
        "multi_latent_ragged_page_attention_v1",
        "page_attention",
        "paged_attention",
        "unified_attention",
        "paged_flash_attention",
    }

    @classmethod
    def build_transformer_metadata(
        cls,
        *,
        postpadded: bool = False,
        starts: tp.Any = None,
        indexes: tp.Any = None,
        cache_view: tp.Any = None,
    ) -> TransformerMetadata:
        """Build transformer-style runtime metadata, inheriting missing starts/indexes from ``cache_view``."""
        if cache_view is not None:
            starts = cache_view.starts if starts is None else starts
            indexes = cache_view.indexes if indexes is None else indexes
        return TransformerMetadata(
            postpadded=postpadded,
            starts=None if starts is None else jnp.asarray(starts, dtype=jnp.int32),
            indexes=None if indexes is None else jnp.asarray(indexes, dtype=jnp.int32),
        )

    @classmethod
    def build_recurrent_metadata(cls) -> RecurrentMetadata:
        """Build recurrent/SSM runtime metadata."""
        return RecurrentMetadata()

    @classmethod
    def build_ragged_page_metadata(
        cls,
        *,
        pages_tables: tp.Any = None,
        block_tables: tp.Any = None,
        context_lens: tp.Any = None,
        seq_lens: tp.Any = None,
        query_start_loc: tp.Any = None,
        num_seqs: tp.Any = None,
        slot_mapping: tp.Any = None,
        position_ids: tp.Any = None,
        request_distribution: tp.Any = None,
        num_kv_update_slices: tp.Any = None,
        version: tp.Literal["v2", "v3"] = "v3",
        page_size: int | None = None,
        prefill_chunk_size: int = 512,
        num_slices_per_kv_cache_update_page: int | None = None,
        scheduled_full: tp.Any = None,
        active_mask_full: tp.Any = None,
        num_computed_tokens: tp.Any = None,
        page_table: tp.Any = None,
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
        ragged_config: RaggedPagesCacheConfig | None = None,
    ) -> RaggedPagesMetadata:
        """Build ragged/paged attention runtime metadata (v2 or v3), computing fields from raw batch inputs if needed."""
        if page_size is None:
            page_size = int(ragged_config.page_size) if ragged_config is not None else 128
        if num_slices_per_kv_cache_update_page is None and ragged_config is not None:
            num_slices_per_kv_cache_update_page = int(ragged_config.num_slices_per_kv_cache_update_page)
        pages_tables = block_tables if pages_tables is None else pages_tables
        context_lens = seq_lens if context_lens is None else context_lens

        has_raw = all(x is not None for x in (scheduled_full, active_mask_full, num_computed_tokens, page_table))
        if (pages_tables is None or context_lens is None or query_start_loc is None) and has_raw:
            computed = cls.compute_ragged_batch_fields_cpu(
                scheduled_full=scheduled_full,
                active_mask_full=active_mask_full,
                num_computed_tokens=num_computed_tokens,
                page_table=page_table,
                version=version,
                page_size=page_size,
                num_slices_per_kv_cache_update_page=num_slices_per_kv_cache_update_page,
                max_num_reqs=max_num_reqs,
                max_num_tokens=max_num_tokens,
                ragged_config=ragged_config,
            )
            pages_tables, context_lens, query_start_loc, num_seqs = (
                computed["pages_tables"],
                computed["context_lens"],
                computed["query_start_loc"],
                computed["num_seqs"],
            )
            request_distribution = computed.get("request_distribution", request_distribution)
            slot_mapping = computed.get("slot_mapping", slot_mapping)
            num_kv_update_slices = computed.get("num_kv_update_slices", num_kv_update_slices)

        if pages_tables is None or context_lens is None or query_start_loc is None:
            raise ValueError(
                "Ragged/paged attention metadata requires `pages_tables` (or `block_tables`), "
                "`context_lens` (or `seq_lens`), and `query_start_loc`."
            )

        ctx_arr = jnp.asarray(context_lens, dtype=jnp.int32)
        if num_seqs is None:
            num_seqs_arr = jnp.array([ctx_arr.shape[0]], dtype=jnp.int32)
        else:
            num_seqs_arr = jnp.asarray(num_seqs, dtype=jnp.int32)
            if num_seqs_arr.ndim == 0:
                num_seqs_arr = num_seqs_arr.reshape(1)

        if version == "v3" and request_distribution is None:
            request_distribution = jnp.stack((jnp.int32(0), jnp.int32(0), num_seqs_arr.reshape(-1)[0]))
        if version == "v2":
            if slot_mapping is None:
                raise ValueError("version='v2' requires `slot_mapping`.")
            if num_kv_update_slices is None:
                num_kv_update_slices = jnp.zeros((1,), dtype=jnp.int32)

        def _opt_i32(x):
            return None if x is None else jnp.asarray(x, dtype=jnp.int32)

        return RaggedPagesMetadata(
            pages_tables=jnp.asarray(pages_tables, dtype=jnp.int32),
            context_lens=ctx_arr,
            query_start_loc=jnp.asarray(query_start_loc, dtype=jnp.int32),
            num_seqs=num_seqs_arr,
            slot_mapping=_opt_i32(slot_mapping),
            position_ids=_opt_i32(position_ids),
            request_distribution=_opt_i32(request_distribution),
            num_kv_update_slices=_opt_i32(num_kv_update_slices),
            version=version,
            num_slices_per_kv_cache_update_page=num_slices_per_kv_cache_update_page,
            page_size=page_size,
            prefill_chunk_size=prefill_chunk_size,
        )

    @classmethod
    def build(
        cls,
        *,
        attention_mechanism: str | None = None,
        expected_cache_type: tp.Literal["auto", "transformer", "ragged", "recurrent"] = "auto",
        postpadded: bool = False,
        starts: tp.Any = None,
        indexes: tp.Any = None,
        cache_view: tp.Any = None,
        **ragged_kwargs,
    ) -> TransformerMetadata | RaggedPagesMetadata | RecurrentMetadata:
        """Auto-select and construct transformer, ragged/paged, or recurrent runtime metadata."""
        mech = (attention_mechanism or "").lower()
        is_ragged_mech = mech in cls._RAGGED_MECH_EXACT or mech.startswith(cls._RAGGED_MECH_PREFIXES)
        has_raw = all(
            ragged_kwargs.get(k) is not None
            for k in ("scheduled_full", "active_mask_full", "num_computed_tokens", "page_table")
        )
        has_tables = ragged_kwargs.get("pages_tables") is not None or ragged_kwargs.get("block_tables") is not None
        if expected_cache_type == "ragged" or (
            expected_cache_type == "auto" and (has_tables or has_raw or is_ragged_mech)
        ):
            return cls.build_ragged_page_metadata(**ragged_kwargs)
        if expected_cache_type == "recurrent":
            return cls.build_recurrent_metadata()
        return cls.build_transformer_metadata(
            postpadded=postpadded, starts=starts, indexes=indexes, cache_view=cache_view
        )

    @staticmethod
    def _ensure_cpu_array(x: tp.Any) -> np.ndarray:
        if x is None:
            raise ValueError("Expected an array-like value, got None.")
        if hasattr(x, "get_cpu_tensor"):
            return np.asarray(x.get_cpu_tensor())
        if hasattr(x, "get_device_tensor"):
            return np.asarray(jax.device_get(x.get_device_tensor()))
        if isinstance(x, jax.Array):
            return np.asarray(jax.device_get(x))
        return np.asarray(x)

    @staticmethod
    def _request_distribution(
        *, scheduled: np.ndarray, mask_reqs: np.ndarray, num_computed: np.ndarray, num_requests: int
    ) -> np.ndarray:
        active_computed = np.where(mask_reqs, num_computed, 0)
        is_decode = (scheduled == 1) & (active_computed > 0)
        decode_count = int(np.sum(is_decode))
        prefill_count = int(np.sum((scheduled > 0) & (~is_decode)))
        return np.array([decode_count, decode_count + prefill_count, num_requests], dtype=np.int32)

    @classmethod
    def _compute_slot_mapping_v2_cpu(
        cls,
        *,
        num_requests: int,
        scheduled: np.ndarray,
        num_computed_tokens: np.ndarray,
        page_table: np.ndarray,
        page_size: int,
        max_pages_per_req: int,
        slices_per_page: int,
        max_padded_slices: int | None,
        pad_value: int = 0,
        fixed_shape: bool = False,
    ) -> tuple[np.ndarray, int]:
        fixed = bool(fixed_shape) and max_padded_slices is not None and int(max_padded_slices) > 0
        empty_width = int(max_padded_slices) if fixed else 1
        if num_requests <= 0:
            return np.full((3, empty_width), pad_value, dtype=np.int32), 0

        sched = scheduled[:num_requests].astype(np.int32, copy=False)
        computed = num_computed_tokens[:num_requests].astype(np.int32, copy=False)
        if not np.any(sched):
            return np.full((3, empty_width), pad_value, dtype=np.int32), 0

        start_tokens, end_tokens = computed, computed + sched
        lps = start_tokens // page_size
        lpe = (np.maximum(end_tokens, 1) - 1) // page_size
        page_lens = np.where(sched > 0, lpe - lps + 1, 0).astype(np.int32)
        if not np.any(page_lens):
            return np.full((3, empty_width), pad_value, dtype=np.int32), 0

        page_cum = np.cumsum(page_lens, dtype=np.int32)
        total_pages = int(page_cum[-1])
        padded = ((total_pages + slices_per_page - 1) // slices_per_page) * slices_per_page
        if max_padded_slices is not None:
            padded = min(int(max_padded_slices), int(padded))
        padded = max(int(padded), 1)
        width = int(max_padded_slices) if fixed else padded

        slot_mapping = np.full((3, width), pad_value, dtype=np.int32)
        indices = np.arange(width, dtype=np.int32)
        active = indices[(indices < total_pages) & (indices < padded)]
        if active.size == 0:
            return slot_mapping, total_pages

        page_cum_prev = np.concatenate(([0], page_cum[:-1]))
        req_for_slice = np.searchsorted(page_cum, active, side="right").astype(np.int32)
        local_off = active - page_cum_prev[req_for_slice]

        pt_flat = page_table[:num_requests, :max_pages_per_req].astype(np.int32).reshape(-1)
        gather_idx = np.clip(req_for_slice * max_pages_per_req + lps[req_for_slice] + local_off, 0, pt_flat.size - 1)
        page_numbers = pt_flat[gather_idx]

        s_mod = start_tokens % page_size
        e_mod = ((np.maximum(end_tokens, 1) - 1) % page_size) + 1
        kv_st = np.where(local_off == 0, s_mod[req_for_slice], 0)
        kv_en = np.where(local_off == (page_lens[req_for_slice] - 1), e_mod[req_for_slice], page_size)
        slice_lens = np.maximum(kv_en - kv_st, 0).astype(np.int32)

        new_kv_start = np.cumsum(slice_lens, dtype=np.int32)
        if new_kv_start.size:
            new_kv_start = np.roll(new_kv_start, 1)
            new_kv_start[0] = 0

        slot_mapping[0, active] = kv_st + page_numbers * page_size
        slot_mapping[1, active] = new_kv_start
        slot_mapping[2, active] = slice_lens
        return slot_mapping, total_pages

    @classmethod
    def _version_fields_cpu(
        cls,
        *,
        version: tp.Literal["v2", "v3"],
        scheduled: np.ndarray,
        mask_reqs: np.ndarray,
        num_computed_np: np.ndarray,
        page_table_np: np.ndarray,
        num_requests: int,
        cap: int,
        max_tokens_cap: int | None,
        max_pages_per_req: int,
        page_size: int | None,
        slices_per_page: int | None,
        ragged_config: RaggedPagesCacheConfig | None,
        pad_value: int = 0,
        fixed_shape: bool = False,
    ) -> dict[str, np.ndarray]:
        if version == "v3":
            return {
                "request_distribution": cls._request_distribution(
                    scheduled=scheduled,
                    mask_reqs=mask_reqs,
                    num_computed=num_computed_np[:cap],
                    num_requests=num_requests,
                )
            }
        if version != "v2":
            raise ValueError(f"Unknown ragged attention version: {version!r}.")
        if page_size is None:
            page_size = int(ragged_config.page_size) if ragged_config is not None else 128
        if slices_per_page is None and ragged_config is not None:
            slices_per_page = int(ragged_config.num_slices_per_kv_cache_update_page)
        if slices_per_page is None:
            raise ValueError("version='v2' requires `num_slices_per_kv_cache_update_page` or ragged_config.")

        max_padded_slices = None
        if ragged_config is not None and hasattr(ragged_config, "get_padded_num_slices"):
            try:
                max_padded_slices = int(ragged_config.get_padded_num_slices(max_tokens_cap, cap))
            except Exception:
                max_padded_slices = None

        fixed = fixed_shape and max_padded_slices is not None and int(max_padded_slices) > 0
        slot_mapping, total_pages = cls._compute_slot_mapping_v2_cpu(
            num_requests=num_requests,
            scheduled=scheduled,
            num_computed_tokens=num_computed_np,
            page_table=page_table_np,
            page_size=int(page_size),
            max_pages_per_req=int(max_pages_per_req),
            slices_per_page=int(slices_per_page),
            max_padded_slices=max_padded_slices,
            pad_value=pad_value if fixed else 0,
            fixed_shape=fixed,
        )
        return {"slot_mapping": slot_mapping, "num_kv_update_slices": np.array([total_pages], dtype=np.int32)}

    @classmethod
    def _prepare_cpu_batch_base(
        cls,
        *,
        scheduled_full: tp.Any,
        active_mask_full: tp.Any,
        num_computed_tokens: tp.Any,
        page_table: tp.Any,
        max_num_reqs: int | None,
        ragged_config: RaggedPagesCacheConfig | None,
        max_pages_per_req: int | None = None,
        extra_cap_bounds: tuple[int, ...] = (),
        default_num_reqs_out_is_cap: bool = False,
    ):
        sched_np = cls._ensure_cpu_array(scheduled_full).astype(np.int32, copy=False)
        active_np = cls._ensure_cpu_array(active_mask_full).astype(bool, copy=False)
        computed_np = cls._ensure_cpu_array(num_computed_tokens).astype(np.int32, copy=False)
        pt_np = cls._ensure_cpu_array(page_table).astype(np.int32, copy=False)

        base_cap = min(int(max_num_reqs or sched_np.shape[0]), sched_np.shape[0])
        cap = min(max(1, base_cap), *extra_cap_bounds) if extra_cap_bounds else base_cap
        num_requests = min(int(np.sum(active_np[:cap])), cap)
        mask_reqs = np.arange(cap) < num_requests
        scheduled = np.where(mask_reqs, sched_np[:cap], 0).astype(np.int32, copy=False)

        qsl = np.zeros((cap + 1,), dtype=np.int32)
        seq_lens = np.zeros((cap,), dtype=np.int32)
        if num_requests > 0:
            qsl[1 : num_requests + 1] = np.cumsum(scheduled[:num_requests], dtype=np.int32)
            qsl[num_requests + 1 :] = qsl[num_requests]
            seq_lens[:num_requests] = computed_np[:num_requests] + scheduled[:num_requests]

        if max_pages_per_req is None:
            max_pages_per_req = (
                int(ragged_config.max_num_pages_per_req)
                if ragged_config is not None and hasattr(ragged_config, "max_num_pages_per_req")
                else int(pt_np.shape[1])
            )
        num_reqs_out = cap if default_num_reqs_out_is_cap else num_requests
        if ragged_config is not None and hasattr(ragged_config, "get_max_num_seqs"):
            try:
                num_reqs_out = min(int(ragged_config.get_max_num_seqs()), cap)
            except Exception:
                pass
        return (
            computed_np,
            pt_np,
            cap,
            num_requests,
            mask_reqs,
            scheduled,
            qsl,
            seq_lens,
            int(max_pages_per_req),
            num_reqs_out,
        )

    @classmethod
    def compute_ragged_batch_fields_cpu(
        cls,
        *,
        scheduled_full: tp.Any,
        active_mask_full: tp.Any,
        num_computed_tokens: tp.Any,
        page_table: tp.Any,
        version: tp.Literal["v2", "v3"],
        page_size: int | None = None,
        num_slices_per_kv_cache_update_page: int | None = None,
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
        ragged_config: RaggedPagesCacheConfig | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute ragged/paged batch fields on CPU as NumPy arrays."""
        computed_np, pt_np, cap, num_requests, mask_reqs, scheduled, qsl, ctx, max_pages, num_reqs_out = (
            cls._prepare_cpu_batch_base(
                scheduled_full=scheduled_full,
                active_mask_full=active_mask_full,
                num_computed_tokens=num_computed_tokens,
                page_table=page_table,
                max_num_reqs=max_num_reqs,
                ragged_config=ragged_config,
            )
        )
        pt_src = pt_np[: min(pt_np.shape[0], num_reqs_out), :max_pages]
        mask_rows = np.arange(num_reqs_out) < min(num_requests, num_reqs_out)
        out: dict[str, np.ndarray] = {
            "pages_tables": np.where(mask_rows[:, None], pt_src, 0).astype(np.int32),
            "context_lens": ctx[:num_reqs_out],
            "query_start_loc": qsl[: num_reqs_out + 1],
            "num_seqs": np.array([num_requests], dtype=np.int32),
        }
        out.update(
            cls._version_fields_cpu(
                version=version,
                scheduled=scheduled,
                mask_reqs=mask_reqs,
                num_computed_np=computed_np,
                page_table_np=pt_np,
                num_requests=num_requests,
                cap=cap,
                max_tokens_cap=max_num_tokens,
                max_pages_per_req=max_pages,
                page_size=page_size,
                slices_per_page=num_slices_per_kv_cache_update_page,
                ragged_config=ragged_config,
            )
        )
        return out

    @staticmethod
    def compute_padded_num_reqs(
        *, num_requests: int, max_num_reqs: int, min_input_pad: int, padded_num_reqs_in: int | None
    ) -> int:
        """Compute a compilation-friendly padded request count."""
        max_reqs, min_pad, nr_safe = max(int(max_num_reqs), 1), max(int(min_input_pad), 1), max(int(num_requests), 1)
        if padded_num_reqs_in is not None:
            return min(max(int(padded_num_reqs_in), nr_safe), max_reqs)
        next_pow2 = 1 << (nr_safe - 1).bit_length()
        return min(min_pad if nr_safe <= min_pad else next_pow2, max_reqs)

    @classmethod
    def compute_paged_attention_batch_fields_cpu(
        cls,
        *,
        num_tokens_static: int,
        scheduled_full: tp.Any,
        active_mask_full: tp.Any,
        token_ids: tp.Any,
        num_computed_tokens: tp.Any,
        page_table: tp.Any,
        padded_num_reqs_in: int | None,
        min_input_pad: int,
        version: tp.Literal["v2", "v3"] = "v3",
        ragged_config: RaggedPagesCacheConfig | None = None,
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
        page_size: int | None = None,
        max_pages_per_req: int | None = None,
        num_slices_per_kv_cache_update_page: int | None = None,
        temperature: tp.Any = None,
        top_p: tp.Any = None,
        top_k: tp.Any = None,
        min_p: tp.Any = None,
        page_table_padding_val: int = 0,
        slot_mapping_padding_val: int = 0,
    ) -> dict[str, np.ndarray]:
        """Compute complete CPU batch fields for paged/ragged attention runners."""
        token_ids_np = cls._ensure_cpu_array(token_ids).astype(np.int32, copy=False)
        if token_ids_np.ndim != 2:
            raise ValueError(f"`token_ids` must be a 2D array, got shape={token_ids_np.shape}")
        active_shape = cls._ensure_cpu_array(active_mask_full).shape[0]
        comp_shape = cls._ensure_cpu_array(num_computed_tokens).shape[0]
        computed_np, pt_np, cap, num_requests, mask_reqs, scheduled, qsl, seq_lens, max_pages, num_reqs_out = (
            cls._prepare_cpu_batch_base(
                scheduled_full=scheduled_full,
                active_mask_full=active_mask_full,
                num_computed_tokens=num_computed_tokens,
                page_table=page_table,
                max_num_reqs=max_num_reqs,
                ragged_config=ragged_config,
                max_pages_per_req=max_pages_per_req,
                extra_cap_bounds=(active_shape, comp_shape, token_ids_np.shape[0]),
                default_num_reqs_out_is_cap=True,
            )
        )
        max_tokens_cap = int(max_num_tokens or num_tokens_static)
        if num_tokens_static > max_tokens_cap:
            raise ValueError(f"`num_tokens_static` ({num_tokens_static}) exceeds `max_num_tokens` ({max_tokens_cap})")

        padded_num_reqs = cls.compute_padded_num_reqs(
            num_requests=num_requests,
            max_num_reqs=cap,
            min_input_pad=min_input_pad,
            padded_num_reqs_in=padded_num_reqs_in,
        )
        logits_indices = np.zeros((cap,), dtype=np.int32)
        if num_requests > 0:
            logits_indices[:num_requests] = qsl[1 : num_requests + 1] - 1

        input_ids_np = np.zeros((num_tokens_static,), dtype=np.int32)
        position_ids_np = np.zeros((num_tokens_static,), dtype=np.int32)
        actual_num_tokens = int(qsl[num_requests]) if num_requests > 0 else 0
        if actual_num_tokens > num_tokens_static:
            raise ValueError(
                f"Scheduled {actual_num_tokens} tokens but `num_tokens_static`={num_tokens_static}; select a larger token bucket."
            )
        if actual_num_tokens > 0:
            token_arange = np.arange(max(int(np.max(scheduled[:num_requests])), 1), dtype=np.int32)
            off = 0
            for req_idx in range(num_requests):
                n = int(scheduled[req_idx])
                if n <= 0:
                    continue
                start, end = int(computed_np[req_idx]), int(computed_np[req_idx]) + n
                if end > token_ids_np.shape[1]:
                    raise ValueError(
                        f"Request {req_idx} scheduled [{start}:{end}] exceeds token_ids width {token_ids_np.shape[1]}."
                    )
                position_ids_np[off : off + n] = start + token_arange[:n]
                input_ids_np[off : off + n] = token_ids_np[req_idx, start:end]
                off += n

        pages_tables = np.full((num_reqs_out, max_pages), int(page_table_padding_val), dtype=np.int32)
        rows = min(int(pt_np.shape[0]), num_reqs_out)
        if rows > 0:
            pages_tables[:rows, :] = pt_np[:rows, :max_pages]
        if num_requests < num_reqs_out:
            pages_tables[num_requests:, :] = int(page_table_padding_val)

        out: dict[str, np.ndarray] = {
            "input_ids": input_ids_np,
            "position_ids": position_ids_np,
            "query_start_loc": qsl,
            "seq_lens": seq_lens,
            "logits_indices": logits_indices[:padded_num_reqs],
            "pages_tables": pages_tables,
            "scheduled": scheduled[:padded_num_reqs],
            "num_requests": np.int32(num_requests),
            "padded_num_reqs": np.int32(padded_num_reqs),
            "actual_num_tokens": np.int32(actual_num_tokens),
        }
        for key, val, dt in (
            ("temperature", temperature, np.float32),
            ("top_p", top_p, np.float32),
            ("top_k", top_k, np.int32),
            ("min_p", min_p, np.float32),
        ):
            if val is not None:
                out[key] = cls._ensure_cpu_array(val).astype(dt, copy=False)[:padded_num_reqs]

        out.update(
            cls._version_fields_cpu(
                version=version,
                scheduled=scheduled,
                mask_reqs=mask_reqs,
                num_computed_np=computed_np,
                page_table_np=pt_np,
                num_requests=num_requests,
                cap=cap,
                max_tokens_cap=max_tokens_cap,
                max_pages_per_req=max_pages,
                page_size=page_size,
                slices_per_page=num_slices_per_kv_cache_update_page,
                ragged_config=ragged_config,
                pad_value=int(slot_mapping_padding_val),
                fixed_shape=True,
            )
        )
        return out
