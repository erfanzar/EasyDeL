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
"""eSurge generation helpers behind the trainers' rollout path."""

from __future__ import annotations

import math
import typing as tp
from collections.abc import Mapping

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from .rollout_consistency import check_replicated_rows

if tp.TYPE_CHECKING:
    from easydel.inference.sampling_params import SamplingParams

logger = get_logger(__name__)

DEFAULT_MAX_NEW_TOKENS = 1024
_DEFAULT_ESURGE_PAGE_SIZE = 128
_DEFAULT_CACHE_CAPACITY_MARGIN = 0.92


def _normalize_stop_strings(value: tp.Any) -> list[str]:
    return [value] if isinstance(value, str) else [str(item) for item in value]


def _normalize_int_list(value: tp.Any) -> list[int]:
    return [int(value)] if isinstance(value, (int, np.integer)) else [int(item) for item in value]


def _normalize_logprobs(value: tp.Any) -> int | None:
    if value is None:
        return None
    return (1 if value else None) if isinstance(value, bool) else int(value)


_SAMPLING_OVERRIDES: dict[str, tuple[str, tp.Callable[[tp.Any], tp.Any]]] = {
    "max_new_tokens": ("max_tokens", int),
    "max_tokens": ("max_tokens", int),
    "temperature": ("temperature", float),
    "top_p": ("top_p", float),
    "min_p": ("min_p", float),
    "top_k": ("top_k", int),
    "num_return_sequences": ("n", int),
    "n": ("n", int),
    "best_of": ("best_of", int),
    "presence_penalty": ("presence_penalty", float),
    "frequency_penalty": ("frequency_penalty", float),
    "repetition_penalty": ("repetition_penalty", float),
    "seed": ("seed", int),
    "stop": ("stop", _normalize_stop_strings),
    "stop_token_ids": ("stop_token_ids", _normalize_int_list),
    "eos_token_id": ("stop_token_ids", _normalize_int_list),
    "stop_pattern": ("stop_pattern", str),
    "bad_words": ("bad_words", _normalize_stop_strings),
    "ignore_eos": ("ignore_eos", bool),
    "min_tokens": ("min_tokens", int),
    "logprobs": ("logprobs", _normalize_logprobs),
    "prompt_logprobs": ("prompt_logprobs", _normalize_logprobs),
    "detokenize": ("detokenize", bool),
    "skip_special_tokens": ("skip_special_tokens", bool),
    "spaces_between_special_tokens": ("spaces_between_special_tokens", bool),
    "include_stop_str_in_output": ("include_stop_str_in_output", bool),
    "ignore_stop_strings_in_reasoning": ("ignore_stop_strings_in_reasoning", bool),
    "truncate_prompt_tokens": ("truncate_prompt_tokens", int),
    "guided_decoding": ("guided_decoding", lambda v: v),
    "logit_bias": ("logit_bias", lambda v: {int(k): float(val) for k, val in dict(v).items()}),
    "allowed_token_ids": ("allowed_token_ids", _normalize_int_list),
    "extra_args": ("extra_args", dict),
}

_ESURGE_OPTIONAL_ATTRS: tuple[tuple[str, str, tp.Callable[[tp.Any], tp.Any] | None], ...] = (
    ("esurge_hbm_utilization", "hbm_utilization", None),
    ("esurge_min_input_pad", "min_input_pad", None),
    ("esurge_page_size", "page_size", None),
    ("esurge_enable_prefix_caching", "enable_prefix_caching", None),
    ("esurge_recurrent_prefix_snapshots", "recurrent_prefix_snapshots", int),
    ("esurge_decode_prefix_snapshots", "decode_prefix_snapshots", bool),
    ("esurge_snapshot_aware_routing", "snapshot_aware_routing", bool),
    ("esurge_dp_admission_hold", "dp_admission_hold", int),
    ("esurge_data_parallelism_axis", "data_parallelism_axis", None),
    ("esurge_sharding_axis_dims", "sharding_axis_dims", None),
    ("esurge_sharding_dcn_axis_dims", "sharding_dcn_axis_dims", None),
    ("esurge_async_scheduling", "async_scheduling", None),
    ("esurge_overlap_execution", "overlap_execution", None),
    ("esurge_max_num_seq_buckets", "max_num_seq_buckets", lambda vs: [int(v) for v in vs]),
)


class EsurgeGenerationArrays(tp.NamedTuple):
    """Token arrays and per-completion records rebuilt from eSurge outputs."""

    prompt_ids: jax.Array
    prompt_mask: jax.Array
    sequences: jax.Array
    completion_ids: jax.Array
    completion_mask: jax.Array
    output_records: list[str]
    reasoning_records: list[str | None]
    tool_call_records: list[list | None]
    raw_output_records: list[str]
    finish_reason_records: list[str | None]
    completion_prompts: list[str | list[dict[str, str]]]
    sampling_per_token_logps: jax.Array | None = None
    completion_weight_versions: jax.Array | None = None


def expand_weight_version_segments(segments: tp.Sequence[tp.Sequence[int]] | None, length: int) -> list[int] | None:
    """Expand ``(start_token_index, version)`` segments into one version per token."""
    if segments is None:
        return None
    versions = [-1] * length
    ordered = sorted((int(start), int(version)) for start, version in segments)
    for pos, (start, version) in enumerate(ordered):
        stop = ordered[pos + 1][0] if pos + 1 < len(ordered) else length
        for idx in range(max(0, start), min(stop, length)):
            versions[idx] = version
    return versions


def _collect_sampling_mapping(params: dict[str, tp.Any], mapping: tp.Mapping[str, tp.Any] | None) -> bool | None:
    if not isinstance(mapping, Mapping):
        return None
    do_sample = bool(mapping["do_sample"]) if mapping.get("do_sample") is not None else None
    layer_stops: list[int] | None = None
    for key, value in mapping.items():
        if value is None or key == "do_sample" or (spec := _SAMPLING_OVERRIDES.get(key)) is None:
            continue
        attr, cast = spec
        converted = cast(value)
        if attr == "stop_token_ids":
            layer_stops = [] if layer_stops is None else layer_stops
            for tid in converted:
                if tid not in layer_stops:
                    layer_stops.append(tid)
        else:
            params[attr] = converted
    if layer_stops is not None:
        params["stop_token_ids"] = layer_stops
    return do_sample


def apply_sampling_overrides(
    sampling_params: SamplingParams, overrides: tp.Mapping[str, tp.Any] | None = None
) -> SamplingParams:
    """Return a validated copy of ``sampling_params`` with ``overrides`` applied."""
    import dataclasses

    from easydel.inference.sampling_params import SamplingParams

    if not overrides:
        return sampling_params
    params = {f.name: getattr(sampling_params, f.name) for f in dataclasses.fields(SamplingParams) if f.init}
    if _collect_sampling_mapping(params, overrides) is False:
        params["temperature"] = 0.0
    return SamplingParams(**params)


def resolve_sampling(
    args: tp.Any,
    overrides: tp.Mapping[str, tp.Any] | None = None,
    *,
    generate_kwargs: tp.Mapping[str, tp.Any] | None = None,
) -> SamplingParams:
    """Build ``SamplingParams`` for one rollout from training arguments and per-call overrides."""
    from easydel.inference.sampling_params import SamplingParams

    max_tokens = getattr(args, "generation_max_new_tokens", None)
    if max_tokens is None:
        max_tokens = getattr(args, "max_completion_length", None)
    params: dict[str, tp.Any] = {
        "max_tokens": int(DEFAULT_MAX_NEW_TOKENS if max_tokens is None else max_tokens),
        "temperature": 0.7
        if getattr(args, "generation_temperature", None) is None
        else float(args.generation_temperature),
        "top_p": 0.95 if getattr(args, "generation_top_p", None) is None else float(args.generation_top_p),
        "top_k": 64 if getattr(args, "generation_top_k", None) is None else int(args.generation_top_k),
        "presence_penalty": float(getattr(args, "generation_presence_penalty", 0.0) or 0.0),
        "frequency_penalty": float(getattr(args, "generation_frequency_penalty", 0.0) or 0.0),
        "repetition_penalty": float(getattr(args, "generation_repetition_penalty", 1.0) or 1.0),
        "n": int(getattr(args, "generation_num_return_sequences", None) or 1),
    }
    do_sample: bool | None = getattr(args, "generation_do_sample", None)
    for layer in (getattr(args, "generation_extra_kwargs", None), overrides, generate_kwargs):
        if (layer_do := _collect_sampling_mapping(params, layer)) is not None:
            do_sample = layer_do
    if do_sample is False:
        params["temperature"] = 0.0
    return SamplingParams(**params)


def generation_length_bound(args: tp.Any) -> int:
    """Return ``B``, the trainer's fixed bound on prompt plus generated tokens."""
    prompt_bound = getattr(args, "max_prompt_length", None)
    if prompt_bound is None:
        prompt_bound = getattr(args, "max_length", None)
    new_tokens = getattr(args, "generation_max_new_tokens", None)
    if new_tokens is None:
        new_tokens = getattr(args, "max_completion_length", None)
    bound = int(prompt_bound or 0) + int(DEFAULT_MAX_NEW_TOKENS if new_tokens is None else new_tokens)
    if (max_length := getattr(args, "max_length", None)) is not None:
        bound = max(bound, int(max_length))
    return bound


def clamp_new_tokens_to_bound(args: tp.Any, *, prompt_len: int, max_new_tokens: int) -> int:
    """Clamp per-turn ``max_new_tokens`` so ``prompt_len + max_new_tokens`` stays within ``B``."""
    requested = max(1, int(max_new_tokens))
    bound = generation_length_bound(args)
    return requested if bound <= 0 else min(requested, max(1, bound - int(prompt_len)))


def _effective_max_num_seqs(args: tp.Any) -> int:
    batch_size = max(int(getattr(args, "total_batch_size", 0) or 0), int(getattr(args, "eval_batch_size", 0) or 0))
    num_gens = max(
        int(getattr(args, "generation_num_return_sequences", None) or 1),
        int(getattr(args, "num_generations", None) or 1),
        int(getattr(args, "num_generations_eval", None) or 1),
    )
    return max(
        batch_size * num_gens, int(getattr(args, "num_env_groups", 0) or 0) * int(getattr(args, "group_size", 0) or 0)
    )


def engine_kwargs(
    args: tp.Any,
    *,
    processor: tp.Any = None,
    prompt_len: int | None = None,
    max_new_tokens: int | None = None,
    max_num_seqs: int | None = None,
) -> dict[str, tp.Any]:
    """Build keyword arguments for ``model.get_esurge`` from trainer arguments."""
    kw: dict[str, tp.Any] = {}
    for attr, key, cast in _ESURGE_OPTIONAL_ATTRS:
        if (val := getattr(args, attr, None)) is not None:
            kw[key] = cast(val) if cast is not None else val

    if args.esurge_max_num_seqs is not None:
        kw["max_num_seqs"] = args.esurge_max_num_seqs
    else:
        kw["max_num_seqs"] = int(max_num_seqs) if max_num_seqs is not None else _effective_max_num_seqs(args)

    if (explicit_cache := getattr(args, "esurge_max_cache_tokens", None)) is not None:
        kw["max_cache_tokens"] = int(explicit_cache)
    elif args.esurge_hbm_utilization is None:
        seq_len = int(getattr(args, "max_length", 0) or 0) or generation_length_bound(args)
        concurrency = int(kw.get("max_num_seqs", 0) or 0)
        if seq_len > 0 and concurrency > 0:
            page_size = max(1, int(getattr(args, "esurge_page_size", None) or _DEFAULT_ESURGE_PAGE_SIZE))
            margin = min(
                max(float(getattr(args, "esurge_cache_capacity_margin", None) or _DEFAULT_CACHE_CAPACITY_MARGIN), 1e-3),
                1.0,
            )
            needed_pages = math.ceil(seq_len / page_size) * concurrency
            pre_pages = math.ceil(needed_pages / margin)
            while int(pre_pages * margin) < needed_pages:
                pre_pages += 1
            kw["max_cache_tokens"] = pre_pages * page_size
            logger.info(
                "eSurge KV-cache auto-sized (no hbm_utilization/max_cache_tokens set): "
                "max_cache_tokens=%s (seq_len=%s, max_num_seqs=%s, page_size=%s, margin=%.2f).",
                kw["max_cache_tokens"],
                seq_len,
                concurrency,
                page_size,
                margin,
            )

    for attr, key in (("esurge_silent_mode", "silent_mode"), ("esurge_runner_verbose", "runner_verbose")):
        if hasattr(args, attr):
            kw[key] = getattr(args, attr)

    if args.esurge_max_num_batched_tokens is not None:
        kw["max_num_batched_tokens"] = args.esurge_max_num_batched_tokens
    else:
        raw_max_len = getattr(args, "max_length", None)
        resolved = int((generation_length_bound(args) or 4096) if raw_max_len is None else raw_max_len)
        kw["max_num_batched_tokens"] = min(resolved, 4096) if resolved > 0 else 4096

    if str(getattr(args, "esurge_distributed_coordination", "replicated") or "replicated").strip().lower() == "zmq":
        import hashlib

        port = int(getattr(args, "esurge_distributed_control_port", 19666) or 19666)
        raw_token = getattr(args, "esurge_distributed_auth_token", None)
        token = (
            raw_token.strip()
            if isinstance(raw_token, str) and raw_token.strip()
            else hashlib.sha256(
                f"{getattr(args, 'model_name', 'easydel')}:{port}:{getattr(args, 'shuffle_seed_train', 0)}".encode()
            ).hexdigest()[:32]
        )
        kw["distributed"] = {
            "coordination": "zmq",
            "distributed_control_port": port,
            "distributed_auth_token": token,
            "distributed_step_timeout_s": 300.0,
            "distributed_heartbeat_timeout_s": 30.0,
        }
    if processor is not None:
        kw["tokenizer"] = processor
    if prompt_len is not None and max_new_tokens is not None:
        kw["max_model_len"] = max(generation_length_bound(args), int(prompt_len) + int(max_new_tokens)) + int(
            kw.get("max_num_seqs", 0) or 0
        )
    return kw


def _flatten_prompt_token_ids(prompt_token_ids: tp.Any) -> list[int]:
    if prompt_token_ids is None:
        return []
    if isinstance(prompt_token_ids, np.ndarray):
        return [int(t) for t in prompt_token_ids.reshape(-1).tolist()]
    out: list[int] = []
    for item in prompt_token_ids:
        if isinstance(item, (int, np.integer)):
            out.append(int(item))
        elif item is not None:
            out.extend(int(t) for t in item)
    return out


def _materialize_rollout_array(arr: np.ndarray, mesh: tp.Any) -> jax.Array:
    if mesh is None:
        return jnp.array(arr)
    from easydel.infra.sharding import replicated_named_sharding

    return jax.make_array_from_callback(arr.shape, replicated_named_sharding(mesh), lambda index: arr[index])


def prompt_token_id_rows(
    input_ids: tp.Any, attention_mask: tp.Any = None, pad_token_id: int | None = None
) -> list[list[int]]:
    """Return the real token ids of each pretokenized prompt row."""
    ids = np.asarray(input_ids)
    if ids.ndim == 1:
        ids = ids[None, :]
    if attention_mask is not None:
        mask = np.asarray(attention_mask).astype(bool)
        if mask.ndim == 1:
            mask = mask[None, :]
        if mask.shape != ids.shape:
            raise ValueError(f"attention_mask shape {mask.shape} does not match input_ids shape {ids.shape}.")
        return [[int(t) for t in row[keep]] for row, keep in zip(ids, mask, strict=True)]
    if pad_token_id is None:
        return [[int(t) for t in row] for row in ids]
    return [[int(t) for t in row if t != pad_token_id] for row in ids]


def extract_completion_tokens_and_logps(
    request_output: tp.Any, *, max_new_tokens: int | None = None
) -> tuple[list[int], list[float] | None, str | None]:
    """Extract completion token IDs, sampled per-token logprobs, and finish reason from one ``RequestOutput``."""
    completions = getattr(request_output, "outputs", None) or ()
    if not completions:
        return [], None, None
    comp = completions[0]
    fr = getattr(comp, "finish_reason", None)
    finish_reason = fr if isinstance(fr, str) else None
    tokens = [int(t) for t in (getattr(comp, "token_ids", None) or ())]
    if max_new_tokens is not None and len(tokens) > int(max_new_tokens):
        tokens = tokens[: int(max_new_tokens)]
    token_lps = getattr(comp, "logprobs", None)
    if token_lps is None or len(token_lps) < len(tokens):
        return tokens, None, finish_reason
    sampled: list[float] = []
    for tok, cands in zip(tokens, token_lps[: len(tokens)], strict=True):
        if not isinstance(cands, tp.Mapping) or tok not in cands:
            return tokens, None, finish_reason
        val = cands[tok]
        sampled.append(float(getattr(val, "logprob", val)))
    return tokens, sampled, finish_reason


def outputs_to_arrays(
    outputs: tp.Sequence[tp.Any],
    *,
    input_ids: tp.Any,
    attention_mask: tp.Any,
    return_prompts: tp.Sequence[tp.Any] | None,
    pad_token_id: int,
    max_seq_len: int,
    max_new_tokens: int,
    mesh: tp.Any = None,
) -> EsurgeGenerationArrays:
    """Build padded prompt, completion and sequence arrays from request-ordered eSurge outputs."""
    prompt_id_rows: list[list[int]] = []
    prompt_mask_rows: list[list[int]] = []
    sequence_rows: list[list[int]] = []
    completion_id_rows: list[list[int]] = []
    completion_mask_rows: list[list[int]] = []
    sampling_logps_rows: list[list[float] | None] = []
    weight_version_rows: list[list[int] | None] = []
    output_records: list[str] = []
    reasoning_records: list[str | None] = []
    tool_call_records: list[list | None] = []
    raw_output_records: list[str] = []
    finish_reason_records: list[str | None] = []
    completion_prompts: list[str | list[dict[str, str]]] = []

    caller_rows = input_ids is not None
    has_mask = attention_mask is not None
    if caller_rows:
        base_ids = np.asarray(input_ids, dtype=np.int32)
        base_ids = base_ids[None, :] if base_ids.ndim == 1 else base_ids
        base_mask = (
            np.ones_like(base_ids, dtype=np.int32)
            if attention_mask is None
            else np.asarray(attention_mask, dtype=np.int32)
        )
        base_mask = base_mask[None, :] if base_mask.ndim == 1 else base_mask
        prompt_id_rows = [[int(t) for t in row] for row in base_ids]
        prompt_mask_rows = [[int(k) for k in row] for row in base_mask]
        if len(outputs) != len(prompt_id_rows):
            raise ValueError(
                f"eSurge returned {len(outputs)} request outputs for {len(prompt_id_rows)} prompt rows; "
                "outputs must be one per prompt, in request order."
            )
        max_seq_len = int(base_ids.shape[-1])
    max_total_len = max_seq_len + max_new_tokens

    for idx, output in enumerate(outputs):
        admitted = _flatten_prompt_token_ids(getattr(output, "prompt_token_ids", None))
        if caller_rows:
            expected = (
                [t for t, k in zip(prompt_id_rows[idx], prompt_mask_rows[idx], strict=True) if k]
                if has_mask
                else [t for t in prompt_id_rows[idx] if t != pad_token_id]
            )
            if admitted and admitted != expected:
                logger.warning(
                    "eSurge admitted prompt tokens (len=%d) differ from caller prompt tokens (len=%d) on row %d; "
                    "reconciling prompt_ids/prompt_mask to match engine conditioning.",
                    len(admitted),
                    len(expected),
                    idx,
                )
                rec = admitted[-max_seq_len:]
                pad = max_seq_len - len(rec)
                prompt_id_rows[idx] = [pad_token_id] * pad + rec
                prompt_mask_rows[idx] = [0] * pad + [1] * len(rec)
            prefix = prompt_id_rows[idx]
        else:
            base = admitted[:max_seq_len]
            pad = max_seq_len - len(base)
            prefix = [pad_token_id] * pad + base
            prompt_id_rows.append(prefix)
            prompt_mask_rows.append([0] * pad + [1] * len(base))

        source_prompt = getattr(output, "prompt", return_prompts[idx] if return_prompts else None)
        single_out = len(output.outputs) == 1
        fallback_text = (output.get_text() if callable(getattr(output, "get_text", None)) else "") if single_out else ""

        for comp in output.outputs:
            completion_prompts.append(source_prompt)
            text = getattr(comp, "text", None)
            if not isinstance(text, str):
                text = (getattr(output, "accumulated_text", "") or fallback_text) if single_out else ""
            output_records.append(text)

            reasoning = getattr(comp, "reasoning_content", None)
            reasoning_records.append(reasoning if isinstance(reasoning, str) else None)
            tc = getattr(comp, "tool_calls", None)
            tool_call_records.append(tc if tc is not None else None)

            raw_text = getattr(comp, "raw_text", None)
            if not isinstance(raw_text, str):
                raw_text = (
                    (
                        getattr(output, "raw_accumulated_text", "")
                        or getattr(output, "accumulated_text", "")
                        or fallback_text
                    )
                    if single_out
                    else text
                )
            raw_output_records.append(raw_text)

            fr = getattr(comp, "finish_reason", None)
            finish_reason_records.append(fr if isinstance(fr, str) else None)

            toks = list(getattr(comp, "token_ids", []) or [])[:max_new_tokens] if comp else []
            clen = len(toks)
            cpad = max_new_tokens - clen
            completion_id_rows.append(toks + [pad_token_id] * cpad)
            completion_mask_rows.append([1] * clen + [0] * cpad)
            tvers = expand_weight_version_segments(getattr(comp, "weight_version_segments", None), clen)
            weight_version_rows.append(None if tvers is None else tvers + [-1] * cpad)

            token_lps = getattr(comp, "logprobs", None)
            if token_lps is None:
                sampling_logps_rows.append(None)
            else:
                if len(token_lps) < clen:
                    raise ValueError("eSurge returned fewer sampled-token log probabilities than completion tokens.")
                sampled = []
                for tok, cands in zip(toks, token_lps[:clen], strict=True):
                    if tok not in cands:
                        raise ValueError(f"eSurge log probabilities omit sampled token {tok}.")
                    val = cands[tok]
                    sampled.append(float(getattr(val, "logprob", val)))
                sampling_logps_rows.append(sampled + [0.0] * cpad)

            seq = prefix + toks
            sequence_rows.append(seq + [pad_token_id] * (max_total_len - len(seq)))

    if not sequence_rows:
        raise RuntimeError("eSurge generation returned no completions")
    if not prompt_id_rows or not prompt_mask_rows:
        raise RuntimeError("Could not determine prompt token metadata for eSurge generation")

    host_cols: dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_id_rows, dtype=np.int32),
        "prompt_mask": np.asarray(prompt_mask_rows, dtype=np.int32),
        "completion_ids": np.asarray(completion_id_rows, dtype=np.int32),
        "completion_mask": np.asarray(completion_mask_rows, dtype=np.int32),
    }
    if any(r is not None for r in sampling_logps_rows):
        if any(r is None for r in sampling_logps_rows):
            raise ValueError("eSurge returned sampled-token log probabilities for only some completions.")
        host_cols["sampling_per_token_logps"] = np.asarray(sampling_logps_rows, dtype=np.float32)
    if any(r is not None for r in weight_version_rows):
        host_cols["completion_weight_versions"] = np.asarray(
            [r if r is not None else [-1] * max_new_tokens for r in weight_version_rows], dtype=np.int32
        )
    check_replicated_rows(mesh, **host_cols)
    arrays = {k: _materialize_rollout_array(v, mesh) for k, v in host_cols.items()}
    sequences = _materialize_rollout_array(np.asarray(sequence_rows, dtype=np.int32), mesh)[
        :, : arrays["prompt_ids"].shape[-1] + arrays["completion_ids"].shape[-1]
    ]
    return EsurgeGenerationArrays(
        prompt_ids=arrays["prompt_ids"],
        prompt_mask=arrays["prompt_mask"],
        sequences=sequences,
        completion_ids=arrays["completion_ids"],
        completion_mask=arrays["completion_mask"],
        output_records=output_records,
        reasoning_records=reasoning_records,
        tool_call_records=tool_call_records,
        raw_output_records=raw_output_records,
        finish_reason_records=finish_reason_records,
        completion_prompts=completion_prompts,
        sampling_per_token_logps=arrays.get("sampling_per_token_logps"),
        completion_weight_versions=arrays.get("completion_weight_versions"),
    )


__all__ = (
    "DEFAULT_MAX_NEW_TOKENS",
    "EsurgeGenerationArrays",
    "apply_sampling_overrides",
    "clamp_new_tokens_to_bound",
    "engine_kwargs",
    "expand_weight_version_segments",
    "generation_length_bound",
    "outputs_to_arrays",
    "prompt_token_id_rows",
    "resolve_sampling",
)
