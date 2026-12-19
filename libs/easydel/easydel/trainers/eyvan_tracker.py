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
"""EasyDeL + JAX adapter over :class:`eyvan.track.EyvanTracker`."""

from __future__ import annotations

import collections.abc
import functools
import math
import os
import random
import re
import secrets
import typing as tp
import warnings
import weakref

import jax
import numpy as np
from eformer.loggings import get_logger
from eyvan.track import EyvanTracker as _CoreEyvanTracker
from eyvan.track import TrackedEpisode, TrackedTurn, normalize_visibility
from eyvan.track import _tracker as _et
from eyvan.track import close_run as close_eyvan_run
from jax import numpy as jnp

from easydel.utils.eyvan_helpers import _ensure_local_eyvan_store_writable, is_eyvan_auto_track_enabled

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# EasyDeL configuration fields and auto-tagging metadata
# ---------------------------------------------------------------------------

EYVAN_CONFIG_FIELDS: tuple[str, ...] = (
    "use_eyvan_track",
    "eyvan_track_uri",
    "eyvan_track_project",
    "eyvan_track_name",
    "eyvan_track_group",
    "eyvan_track_owner",
    "eyvan_track_visibility",
    "eyvan_track_experiment",
    "eyvan_track_tags",
    "eyvan_track_flush_interval_s",
    "eyvan_report_progress",
)

EYVAN_MAX_ROLLOUTS_PER_STEP = _et.MAX_ROLLOUTS_PER_STEP
EYVAN_MAX_COMPLETION_GROUPS_PER_STEP = _et.MAX_COMPLETION_GROUPS_PER_STEP
EYVAN_MAX_GROUP_SIZE = _et.MAX_GROUP_SIZE
EYVAN_MAX_ROLLOUT_STEPS = _et.MAX_ROLLOUT_STEPS
EYVAN_MAX_TEXT_LEN = _et.MAX_TEXT_LEN
EYVAN_MAX_OBS_PREVIEW_CHARS = _et.MAX_OBS_PREVIEW_CHARS
EYVAN_TABLE_MAX_ROWS = _et.TABLE_MAX_ROWS
EYVAN_TABLE_MAX_COLUMNS = _et.TABLE_MAX_COLUMNS

_EYVAN_DEFAULT_TAGS: tuple[str, ...] = ("EasyDeL", "Jax", "Train")
_EYVAN_MAX_TAGS = _et.MAX_TAGS
_EYVAN_MAX_TAG_LEN = _et.MAX_TAG_LEN
_EYVAN_MAX_NAME_LEN = _et.MAX_NAME_LEN
_EYVAN_MAX_AUTO_NAME_LEN = 64
_EYVAN_MAX_ENV_LEN = _et.MAX_ENV_LEN
_EYVAN_INIT_LOCK = _et._INIT_LOCK
_EYVAN_SYSTEM_RANDOM = secrets.SystemRandom()

_EYVAN_TAG_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")
_EYVAN_NAME_TOKEN_UNSAFE_RE = re.compile(r"[^a-z0-9-]+")
_EYVAN_GPU_CHIP_RE = re.compile(
    r"\b(gb200|b200|b100|h200|h100|a100|a10g|a10|l40s|l40|l4|v100|t4|mi325x|mi300x|mi250x|mi250)\b"
)
_EYVAN_RTX_CHIP_RE = re.compile(r"\brtx[\s_-]*(\d{4}(?:[\s_-]*ti)?)\b")
_EYVAN_TPU_GEN_RE = re.compile(r"\bv(\d+[a-z]?)(?:[-_\s]|$)")
_EYVAN_GCP_ZONE_RE = re.compile(r"^([a-z0-9]+-[a-z0-9]+)-[a-z]$")

_EYVAN_NAME_ADJECTIVES: tuple[str, ...] = tuple(
    "agate amber arctic astral azure brisk cedar cobalt coral crisp crimson dawn dusk emerald feral flint frost "
    "gilded glacier golden granite harbor ivory jade keen lively lunar marble misty noble obsidian ochre opal "
    "pine polar quartz quiet radiant rapid scarlet silver solar steady storm swift velvet vivid zephyr".split()
)
_EYVAN_NAME_NOUNS: tuple[str, ...] = tuple(
    "badger beacon bison canyon comet condor coyote crane crest drift eagle falcon fjord forge fox grove hawk "
    "heron horizon ibex kestrel lantern lynx meadow mesa nebula orbit osprey otter owl peak phoenix pioneer "
    "plume puma quasar raven ridge river spark sparrow summit swift tiger trail vector wolf wren".split()
)
_EYVAN_GENERIC_MODEL_NAMES: frozenset[str] = frozenset(
    {
        "",
        *"auto base base-trainer base_trainer basetrainer default easydel easydel-model easydel_model "
        "model module none trainer unknown unnamed".split(),
    }
)
_EYVAN_GENERIC_TRAINER_SLUGS: frozenset[str] = frozenset(
    {"", *"base base_trainer basetrainer default none trainer training training_arguments trainingarguments".split()}
)

_CANONICAL_TRAINER_SLUGS: tuple[str, ...] = tuple(
    "agentflow agentic_moshpit async_grpo bco compaction_rl cpo distillation dpo dppo embedding esurge gdpo gfpo "
    "gkd gmpo gold grpo grpo_replay_buffer gspo gspo_token kto minillm nash_md nemo_gym on_policy_distillation "
    "online_dpo online_rl orpo papo ppo prm reinforce_plus_plus reward rloo rlvr sao sdft sdpo seq_kd sft "
    "sparse_distillation speculative_decoding ssd tpo vapo xpo".split()
)
_EYVAN_TRAINER_ALIASES: dict[str, str] = {
    **{slug: slug for slug in _CANONICAL_TRAINER_SLUGS},
    **{slug.replace("_", ""): slug for slug in _CANONICAL_TRAINER_SLUGS},
    "agent_flow": "agentflow",
    "agent-flow": "agentflow",
    "agentic-moshpit": "agentic_moshpit",
    "grpo_with_replay_buffer": "grpo_replay_buffer",
    "grpowithreplaybuffer": "grpo_replay_buffer",
    "online_actor_critic": "online_rl",
    "self_distillation": "sdft",
    "selfdistillation": "sdft",
}
_EYVAN_RL_TRAINER_SLUGS: frozenset[str] = frozenset(
    "agentflow agentic_moshpit async_grpo compaction_rl dppo gdpo gfpo gmpo grpo grpo_replay_buffer gspo gspo_token "
    "minillm nash_md nemo_gym online_dpo online_rl papo ppo reinforce_plus_plus rloo rlvr sao sdpo tpo vapo xpo".split()
)
_QUANT_ATTR_KEYS: tuple[str, ...] = (
    "quant_method",
    "quant_type",
    "quant_dtype",
    "quantization_type",
    "mode",
    "method",
)


# ---------------------------------------------------------------------------
# Lazy import hooks (overridable by tests) and JAX host-array helpers
# ---------------------------------------------------------------------------


def _lazy_import(module_name: str) -> tp.Any:
    import importlib

    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _import_eyvan():
    return _lazy_import("eyvan")


def _import_eyvan_track():
    return _lazy_import("eyvan.track")


def _import_eyvan_storage():
    return _lazy_import("eyvan.storage")


def clear_eyvan_auto_caches() -> None:
    """Clear process-level Eyvan auto-detection caches (used by tests)."""
    _et.clear_auto_caches()


def detect_gcp_context() -> tp.Any:
    """Safely fetch and cache ``eyvan.storage.detect_gcp_context()`` without raising."""
    return _et.detect_gcp_context(storage_loader=_import_eyvan_storage)


def resolve_default_tracking_uri(*, explicit_uri: str | None, project: str, org: str = "default") -> str | None:
    """Resolve the Eyvan tracking store URI with zero-config default bucket discovery."""
    return _et.resolve_default_tracking_uri(
        explicit_uri=explicit_uri, project=project, org=org, storage_loader=_import_eyvan_storage
    )


def is_real_numeric_dtype(dtype: tp.Any) -> bool:
    """Return True for real numeric or boolean NumPy/JAX dtypes, explicitly excluding complex dtypes."""
    if dtype == jnp.bfloat16:
        return True
    return (np.issubdtype(dtype, np.number) and not np.issubdtype(dtype, np.complexfloating)) or dtype == np.bool_


def is_local_jax_array(value: tp.Any) -> bool:
    """Return True when a JAX array can be read locally without cross-host collectives."""
    if getattr(value, "is_fully_addressable", True):
        return True
    if getattr(value, "is_fully_replicated", False):
        return bool(getattr(getattr(value, "sharding", None), "has_addressable_devices", True))
    return False


def safe_device_get(value: tp.Any) -> tuple[bool, tp.Any]:
    """Read a host or locally-addressable/replicated JAX array without triggering cross-host collectives."""
    if isinstance(value, jax.Array):
        if not is_local_jax_array(value):
            return False, None
        raw = jax.device_get(value)
        if getattr(raw, "dtype", None) == jnp.bfloat16:
            raw = np.asarray(raw, dtype=np.float32)
        return True, raw
    return _et.default_read_array(value)


def to_host_numpy(arr: tp.Any) -> np.ndarray:
    """Bring a host or (potentially non-fully-addressable sharded) JAX array to host NumPy safely."""
    if isinstance(arr, jax.Array):
        if not is_local_jax_array(arr):
            from jax.experimental import multihost_utils

            return np.asarray(multihost_utils.process_allgather(arr, tiled=True))
        return np.asarray(jax.device_get(arr))
    return np.asarray(arr)


def to_host_numpy_local_only(arr: tp.Any) -> np.ndarray | None:
    """Convert an array to host NumPy without invoking any cross-host collective."""
    if arr is None:
        return None
    ok, host_raw = safe_device_get(arr)
    if not ok or host_raw is None:
        return None
    host = np.asarray(host_raw)
    if not is_real_numeric_dtype(host.dtype):
        return None
    return host.astype(np.float32) if host.dtype == jnp.bfloat16 else host


def extract_step(state: tp.Any, fallback: int = 0) -> int:
    """Safely extract a non-negative Python int step from ``state`` without cross-host collectives."""
    raw = getattr(state, "step", None) if state is not None else None
    if raw is None:
        return max(0, int(fallback))
    try:
        ok, host_val = safe_device_get(raw)
        if not ok:
            return max(0, int(fallback))
        if isinstance(host_val, np.ndarray):
            host_val = host_val.reshape(()).item()
        elif isinstance(host_val, np.generic):
            host_val = host_val.item()
        return max(0, int(host_val))
    except Exception:
        return max(0, int(fallback))


# ---------------------------------------------------------------------------
# Re-exported & JAX-wired utilities backed by eyvan.track._tracker
# ---------------------------------------------------------------------------

in_workload_env = _et.in_workload_env
sanitize_key = _et.sanitize_key
sanitize_utf8_text = _et.sanitize_utf8_text
clip_text = _et.clip_text
sanitize_text_label = _et.sanitize_text_label
select_rollout_sample_indices = _et.select_rollout_sample_indices
encode_action_labels = _et.encode_action_labels


def trainer_logging_config(value: tp.Any) -> tp.Any:
    """Remove rollout credentials from tracker payloads, including nested trainer configs."""
    if isinstance(value, dict):
        return {
            k: trainer_logging_config(v)
            for k, v in value.items()
            if k not in {"esurge_distributed_auth_token", "distributed_auth_token"}
        }
    if isinstance(value, (list, tuple)):
        return [trainer_logging_config(item) for item in value]
    return value


sanitize_slug = functools.partial(_et.sanitize_slug, fallback="easydel")
sanitize_tags = functools.partial(_et.sanitize_tags, default_tags=_EYVAN_DEFAULT_TAGS)
to_scalar = functools.partial(_et.to_scalar, read_array=safe_device_get)
coerce_int = functools.partial(_et.coerce_int, read_array=safe_device_get)
coerce_sequence = functools.partial(_et.coerce_sequence, read_array=safe_device_get)
normalize_meta_value = functools.partial(_et.normalize_meta_value, read_array=safe_device_get)
sanitize_axes = functools.partial(_et.sanitize_axes, read_array=safe_device_get)
sanitize_extra = functools.partial(_et.sanitize_extra, read_array=safe_device_get)
normalize_rollout_actions = functools.partial(_et.normalize_rollout_actions, read_array=safe_device_get)
compute_per_episode_kl = functools.partial(_et.compute_per_episode_kl, read_array=safe_device_get)
align_weighted_reward_components = functools.partial(_et.align_weighted_reward_components, read_array=safe_device_get)


def histogram_tuple_to_samples(
    bin_counts: tp.Any, bin_edges: tp.Any, *, max_samples: int = _et.HISTOGRAM_MAX_SAMPLES
) -> np.ndarray:
    """Convert pre-binned ``(bin_counts, bin_edges)`` to a bounded host float64 NumPy array."""
    return np.asarray(
        _et.histogram_tuple_to_samples(bin_counts, bin_edges, max_samples=max_samples, read_array=safe_device_get),
        dtype=np.float64,
    )


def compute_icepop_active_ratios(is_ratio_np: tp.Any, active_mask: tp.Any) -> tuple[np.ndarray, float, float, float]:
    """Compute IcePop / IS ratio statistics over active action tokens (``active_mask > 0``)."""
    active, ratio_mean, ratio_max, masked_frac = _et.compute_icepop_active_ratios(
        is_ratio_np, active_mask, read_array=safe_device_get
    )
    return np.asarray(active, dtype=np.float32), ratio_mean, ratio_max, masked_frac


# ---------------------------------------------------------------------------
# Multi-host GCE TPU rank alignment
# ---------------------------------------------------------------------------


def _safe_call(fn: tp.Callable[[], tp.Any], default: tp.Any = None) -> tp.Any:
    try:
        return fn()
    except Exception:
        return default


def effective_rank(env: tp.Mapping[str, str] | None = None) -> int:
    """Return the effective Eyvan distributed process rank matching ``eyvan.track.start``."""
    src = os.environ if env is None else env
    for key in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"):
        raw = (src.get(key) or "").strip()
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                pass
    return max(0, int(_safe_call(jax.process_index, 0)))


def resolve_rank_environment(*, log_all_workers: bool = False) -> dict[str, str] | None:
    """Return an environment copy aligning Eyvan's tracking rank with ``jax.process_index()``."""
    try:
        proc_idx = int(jax.process_index())
    except Exception:
        return None
    has_explicit_rank = bool(
        os.environ.get("EYVAN_DISTRIBUTED_PROCESS_ID", "").strip() or os.environ.get("JAX_PROCESS_ID", "").strip()
    )
    if has_explicit_rank:
        if not log_all_workers and proc_idx == 0:
            is_gcetpu = os.environ.get("EYVAN_JAX_CLUSTER_DETECTION", "").strip().lower() == "gcetpu"
            is_multihost = int(_safe_call(jax.process_count, 1)) > 1
            if is_gcetpu or is_multihost:
                return {**os.environ, "EYVAN_DISTRIBUTED_PROCESS_ID": "0", "JAX_PROCESS_ID": "0"}
        return None
    if proc_idx <= 0:
        return None
    return {**os.environ, "JAX_PROCESS_ID": str(proc_idx)}


# ---------------------------------------------------------------------------
# EasyDeL auto-naming and auto-tagging helpers
# ---------------------------------------------------------------------------


def _camel_to_snake(text: str) -> str:
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1).lower()


def _clean_name_token(text: str) -> str:
    return re.sub(r"-{2,}", "-", _EYVAN_NAME_TOKEN_UNSAFE_RE.sub("-", text.strip().lower())).strip(".-")


def normalize_trainer_slug(raw: tp.Any) -> str | None:
    """Normalize a trainer prefix, class name, or config name to a concise lowercase slug."""
    if raw is None or not (text := str(raw).strip()):
        return None
    for suffix in ("Trainer", "Config", "Arguments"):
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text[: -len(suffix)]
    compact_key = re.sub(r"[^a-z0-9]+", "", text.lower())
    if compact_key in _EYVAN_TRAINER_ALIASES:
        return _EYVAN_TRAINER_ALIASES[compact_key]
    snake = re.sub(r"_+", "_", _EYVAN_TAG_SLUG_UNSAFE_RE.sub("_", _camel_to_snake(text))).strip("._-")
    if snake in _EYVAN_TRAINER_ALIASES:
        return _EYVAN_TRAINER_ALIASES[snake]
    if not snake or snake in _EYVAN_GENERIC_TRAINER_SLUGS or compact_key in _EYVAN_GENERIC_TRAINER_SLUGS:
        return None
    return snake[:_EYVAN_MAX_TAG_LEN]


def extract_model_slug(
    model_name: tp.Any = None, *, model: tp.Any = None, prefer_model_type: bool = True, for_run_name: bool = False
) -> str | None:
    """Extract a clean lowercase model slug from ``model`` or ``model_name``, skipping generic placeholders."""
    candidates: list[str] = []
    if model is not None:
        inner = getattr(model, "model", model)
        for val in (getattr(getattr(inner, "config", None), "model_type", None), getattr(inner, "_model_type", None)):
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())

    name_candidate: str | None = None
    if isinstance(model_name, str) and model_name.strip():
        segments = [
            seg for seg in model_name.strip().rstrip("/").replace("\\", "/").split("/") if seg and not seg.endswith(":")
        ]
        if segments:
            chosen = segments[-1]
            if len(segments) >= 2 and re.fullmatch(r"(?:checkpoint|ckpt|step|run)[-_]?\d+", chosen.lower()):
                chosen = segments[-2]
            name_candidate = chosen

    ordered = [*candidates, name_candidate] if prefer_model_type else [name_candidate, *candidates]
    for item in ordered:
        if not item:
            continue
        lower = item.strip().lower()
        if lower in _EYVAN_GENERIC_MODEL_NAMES:
            continue
        if for_run_name:
            slug = _clean_name_token(lower)
        else:
            slug = re.sub(r"-{2,}", "-", _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", lower)).strip("._-")
        if slug and slug not in _EYVAN_GENERIC_MODEL_NAMES:
            return slug[:_EYVAN_MAX_TAG_LEN]
    return None


def _extract_env_raw(spec: tp.Any, *, allow_private_fn: bool, fallback_type_name: bool) -> str | None:
    explicit = getattr(spec, "environment_name", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if isinstance(spec, str):
        return spec.strip() or None
    if isinstance(spec, collections.abc.Mapping):
        raw = spec.get("name") or spec.get("type")
        return raw.strip() or None if isinstance(raw, str) else None
    if isinstance(spec, type):
        return spec.__name__
    fn_target = spec.func if isinstance(spec, functools.partial) else (spec if callable(spec) else None)
    if fn_target is not None:
        fn_name = getattr(fn_target, "__name__", None)
        if (
            isinstance(fn_name, str)
            and fn_name
            and fn_name != "<lambda>"
            and (allow_private_fn or not fn_name.startswith("_"))
        ):
            return fn_name
        return None
    if fallback_type_name and spec is not None:
        cls_name = type(spec).__name__
        if cls_name and cls_name not in {"function", "method", "builtin_function_or_method"}:
            return cls_name
    return None


def resolve_env_name(spec: tp.Any, fallback: str = "agent_flow") -> str:
    """Resolve a clean 1..128 character Eyvan environment name from ``spec``."""
    candidate = _extract_env_raw(spec, allow_private_fn=False, fallback_type_name=True)
    return ((candidate or fallback).strip() or fallback)[:_EYVAN_MAX_ENV_LEN]


def extract_env_slug(env_name: tp.Any) -> str | None:
    """Normalize an environment identifier into a compact lowercase tag slug."""
    if env_name is None:
        return None
    raw = _extract_env_raw(env_name, allow_private_fn=True, fallback_type_name=False)
    if not raw:
        return None
    slug = re.sub(r"_+", "_", _EYVAN_TAG_SLUG_UNSAFE_RE.sub("_", _camel_to_snake(raw.lstrip("_")))).strip("._-")
    if not slug or slug in {"none", "unknown", "default"}:
        return None
    return slug[: _EYVAN_MAX_TAG_LEN - 4]


def extract_quantization_method(obj: tp.Any) -> str | None:
    """Extract a normalized quantization method name from a mode string, config object, or mapping."""
    if obj is None or isinstance(obj, bool):
        return None
    if hasattr(obj, "value") and isinstance(obj.value, str):
        obj = obj.value
    if isinstance(obj, str):
        cleaned = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", obj.strip().lower()).strip("._-")
        return cleaned[: _EYVAN_MAX_TAG_LEN - 6] if cleaned and cleaned not in {"none", "false"} else None
    getter = obj.get if isinstance(obj, collections.abc.Mapping) else functools.partial(getattr, obj)
    for key in _QUANT_ATTR_KEYS:
        val = getter(key, None)
        if val is not None and (found := extract_quantization_method(val)):
            return found
    return None


def normalize_chip_generation(device_kind: str | None, accelerator_type: str | None = None) -> str | None:
    """Normalize a JAX ``device_kind`` or GCP ``accelerator_type`` into a concise chip generation tag."""
    for raw in (device_kind, accelerator_type):
        if not isinstance(raw, str) or not (text := raw.strip().lower()) or text in {"cpu", "host"}:
            continue
        if any(k in text for k in ("v6e", "v6 lite", "v6_lite", "v6lite", "trillium")):
            return "v6e"
        if any(k in text for k in ("v5e", "v5 lite", "v5_lite", "v5lite")):
            return "v5e"
        if "v5p" in text or ("tpu" in text and re.search(r"\bv5(?:\b|[-_])", text)):
            return "v5p"
        if (gpu_match := _EYVAN_GPU_CHIP_RE.search(text)) is not None:
            return gpu_match.group(1)
        if (rtx_match := _EYVAN_RTX_CHIP_RE.search(text)) is not None:
            return "rtx" + re.sub(r"[\s_-]+", "", rtx_match.group(1))
        if ("tpu" in text or re.match(r"^v\d+[a-z]?-\d+$", text)) and (tpu_match := _EYVAN_TPU_GEN_RE.search(text)):
            return f"v{tpu_match.group(1)}"
    return None


def detect_hardware_tags() -> tuple[str, ...]:
    """Detect metadata-only hardware, topology, and GCP region tags without JAX collectives or compiles."""
    tags: list[str] = []
    raw_backend = str(_safe_call(jax.default_backend, "") or "").strip().lower()
    if raw_backend in {"cuda", "rocm", "gpu"}:
        platform: str | None = "gpu"
    elif raw_backend in {"tpu", "cpu"}:
        platform = raw_backend
    elif raw_backend:
        platform = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", raw_backend).strip("._-") or None
    else:
        platform = None

    total_devices = max(0, int(_safe_call(jax.device_count, 0) or 0))
    local_devices = max(0, int(_safe_call(jax.local_device_count, 0) or 0))
    process_count = max(1, int(_safe_call(jax.process_count, 1) or 1))
    local_devs = _safe_call(jax.local_devices, None) or ()
    kind = getattr(local_devs[0], "device_kind", None) if local_devs else None
    device_kind = kind.strip() if isinstance(kind, str) and kind.strip() else None

    gcp_ctx = detect_gcp_context()
    accel_type = getattr(gcp_ctx, "accelerator_type", None) if gcp_ctx is not None else None
    chip_gen = normalize_chip_generation(device_kind, accel_type)

    if platform:
        tags.append(platform)
    if chip_gen:
        tags.append(chip_gen)
        if process_count > 1:
            per_host = local_devices if local_devices > 0 else (total_devices // process_count)
            if per_host > 0:
                tags.append(f"{chip_gen}-{per_host}x{process_count}")
            elif total_devices > 0:
                tags.append(f"{chip_gen}-{total_devices}")
        elif total_devices > 0:
            tags.append(f"{chip_gen}-{total_devices}")
    if platform in {"tpu", "gpu"} and total_devices > 1:
        tags.append(f"{total_devices}-chips")

    if gcp_ctx is not None:
        raw_region = getattr(gcp_ctx, "region", None)
        if not (isinstance(raw_region, str) and raw_region.strip()):
            raw_zone = getattr(gcp_ctx, "zone", None)
            if isinstance(raw_zone, str) and (zm := _EYVAN_GCP_ZONE_RE.match(raw_zone.strip().lower())):
                raw_region = zm.group(1)
        if isinstance(raw_region, str) and raw_region.strip():
            region_slug = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", raw_region.strip().lower()).strip("._-")
            if region_slug:
                tags.append(region_slug[:_EYVAN_MAX_TAG_LEN])

    return tuple(dict.fromkeys(tags))


def _fallback_generate_run_name(*, prefix: str | None = None, seed: int | None = None) -> str:
    rng = random.Random(seed) if seed is not None else _EYVAN_SYSTEM_RANDOM
    suffix = f"{rng.choice(_EYVAN_NAME_ADJECTIVES)}-{rng.choice(_EYVAN_NAME_NOUNS)}-{rng.randint(1, 99)}"
    if prefix and (clean_prefix := _clean_name_token(str(prefix))):
        max_prefix = _EYVAN_MAX_AUTO_NAME_LEN - len(suffix) - 1
        if max_prefix > 0 and (clipped := clean_prefix[:max_prefix].rstrip(".-")):
            return f"{clipped}-{suffix}"
    return suffix[:_EYVAN_MAX_AUTO_NAME_LEN]


def generate_run_name(*, prefix: str | None = None, seed: int | None = None) -> str:
    """Generate a readable W&B-style run name (<=64 chars) via ``eyvan.track.generate_run_name`` or stdlib fallback."""
    clean_prefix = (_clean_name_token(str(prefix))[:36].rstrip(".-") or None) if prefix else None
    eyvan_track = _import_eyvan_track()
    gen_fn = getattr(eyvan_track, "generate_run_name", None) if eyvan_track is not None else None
    if callable(gen_fn):
        try:
            generated = gen_fn(prefix=clean_prefix, seed=seed) if seed is not None else gen_fn(prefix=clean_prefix)
            if isinstance(generated, str) and (candidate := generated.strip()):
                if len(candidate) <= _EYVAN_MAX_AUTO_NAME_LEN:
                    return candidate
                if clean_prefix and candidate.startswith(f"{clean_prefix}-"):
                    tail = candidate[len(clean_prefix) + 1 :]
                    budget = _EYVAN_MAX_AUTO_NAME_LEN - len(tail) - 1
                    if budget > 0 and (clipped := clean_prefix[:budget].rstrip(".-")):
                        return f"{clipped}-{tail}"
                    return tail[:_EYVAN_MAX_AUTO_NAME_LEN].strip(".-") or "easydel-run"
                return candidate[:_EYVAN_MAX_AUTO_NAME_LEN].rstrip(".-") or "easydel-run"
        except Exception:
            pass
    return _fallback_generate_run_name(prefix=clean_prefix, seed=seed)


def _runtime_ctx(args: tp.Any) -> dict[str, tp.Any]:
    return args.__dict__.get("_eyvan_runtime_context", {}) if args is not None and hasattr(args, "__dict__") else {}


def _detect_peft_flags(
    *, args: tp.Any = None, trainer: tp.Any = None, model: tp.Any = None, ctx: tp.Mapping[str, tp.Any] = ()
) -> tuple[bool, bool]:
    ctx_map = ctx if isinstance(ctx, collections.abc.Mapping) else {}
    lora = bool(ctx_map.get("lora_active", False))
    peft = bool(ctx_map.get("peft_active", False))
    inner = getattr(model, "model", model) if model is not None else None
    if (inner is not None and bool(getattr(inner, "lora_is_enabled", False))) or (
        trainer is not None and bool(getattr(trainer, "lora_is_enabled", False))
    ):
        lora = True
    if args is not None:
        sel = getattr(args, "trainable_selector", None)
        if isinstance(sel, str) and "lora" in sel.lower():
            lora = True
        elif isinstance(sel, collections.abc.Iterable) and not isinstance(sel, (str, bytes)):
            if any("lora" in getattr(s, "__name__", str(s)).lower() for s in sel):
                lora = True
        if getattr(args, "lora_config", None) is not None or bool(getattr(args, "use_lora", False)):
            lora = True
    peft_cfg = (getattr(args, "peft_config", None) if args is not None else None) or (
        getattr(trainer, "peft_config", None) if trainer is not None else None
    )
    if peft_cfg is not None:
        peft = True
        if "lora" in type(peft_cfg).__name__.lower() or "lora" in str(getattr(peft_cfg, "peft_type", "")).lower():
            lora = True
    return lora, peft


def _iter_trainer_slug_candidates(
    args: tp.Any, trainer: tp.Any, ctx: tp.Mapping[str, tp.Any], extra: tp.Iterable[tp.Any] = ()
) -> list[str]:
    slugs: list[str] = []
    for candidate in (
        *extra,
        *(ctx.get("extra_trainer_tags") or ()),
        ctx.get("trainer_slug"),
        getattr(args, "trainer_prefix", None),
        type(trainer).__name__ if trainer is not None else None,
        type(args).__name__ if args is not None else None,
    ):
        slug = normalize_trainer_slug(candidate)
        if slug and slug not in slugs:
            slugs.append(slug)
    return slugs


def resolve_run_name(
    args: tp.Any = None,
    *,
    explicit_name: str | None = None,
    wandb_name: str | None = None,
    model_name: str | None = None,
    model: tp.Any = None,
    trainer: tp.Any = None,
    trainer_slug: str | None = None,
    seed: int | None = None,
) -> str:
    """Resolve an Eyvan run name: explicit name -> ``wandb_name`` -> cached W&B-style auto name."""
    for raw in (
        explicit_name if explicit_name is not None else getattr(args, "eyvan_track_name", None),
        wandb_name if wandb_name is not None else getattr(args, "wandb_name", None),
    ):
        if isinstance(raw, str) and raw.strip():
            return sanitize_utf8_text(raw.strip(), _EYVAN_MAX_NAME_LEN).strip() or "easydel-run"

    if args is not None and seed is None and hasattr(args, "__dict__"):
        cached = args.__dict__.get("_eyvan_auto_run_name")
        if isinstance(cached, str) and cached.strip():
            return cached

    ctx = _runtime_ctx(args)
    resolved_model_name = model_name if model_name is not None else getattr(args, "model_name", None)
    model_token = extract_model_slug(resolved_model_name, model=model, prefer_model_type=False, for_run_name=True)
    if not model_token and isinstance(ctx_ms := ctx.get("model_slug"), str) and ctx_ms:
        model_token = _clean_name_token(ctx_ms) or None

    slugs = _iter_trainer_slug_candidates(args, trainer, ctx, (trainer_slug,))
    trainer_token = slugs[0].replace("_", "-") if slugs else None

    prefix_parts: list[str] = []
    if model_token:
        prefix_parts.append(model_token[:20].rstrip(".-"))
    if trainer_token and trainer_token not in prefix_parts:
        prefix_parts.append(trainer_token[:16].rstrip(".-"))
    prefix = "-".join(p for p in prefix_parts if p) or None

    generated = generate_run_name(prefix=prefix, seed=seed)
    if args is not None and seed is None and hasattr(args, "__dict__"):
        args.__dict__["_eyvan_auto_run_name"] = generated
    return generated


def merge_tags(auto_tags: tp.Iterable[tp.Any] | None, user_tags: tp.Iterable[tp.Any] | None) -> tuple[str, ...]:
    """Merge auto-detected and user tags cleanly within Eyvan's 64-tag / 64-char limits."""

    def _clean(items: tp.Iterable[tp.Any] | None) -> list[str]:
        out: list[str] = []
        seen_local: set[str] = set()
        for raw in items or ():
            if raw is not None and (tag := sanitize_utf8_text(str(raw).strip(), _EYVAN_MAX_TAG_LEN).strip()):
                if tag not in seen_local:
                    seen_local.add(tag)
                    out.append(tag)
        return out

    clean_user = _clean(user_tags)[:_EYVAN_MAX_TAGS]
    clean_auto = _clean(auto_tags)
    user_set = set(clean_user)
    kept_auto = set([t for t in clean_auto if t not in user_set][: max(0, _EYVAN_MAX_TAGS - len(clean_user))])
    merged: list[str] = []
    seen: set[str] = set()
    for tag in (*clean_auto, *clean_user):
        if tag not in seen and (tag in user_set or tag in kept_auto):
            seen.add(tag)
            merged.append(tag)
            if len(merged) >= _EYVAN_MAX_TAGS:
                break
    return tuple(merged)


def auto_detect_tags(
    args: tp.Any,
    *,
    trainer: tp.Any = None,
    model: tp.Any = None,
    env_name: str | None = None,
    extra_trainer_tags: tp.Iterable[str] | None = None,
    include_user_tags: bool = True,
) -> tuple[str, ...]:
    """Auto-detect rich framework, trainer, RL/feature, model, and hardware tags for Eyvan tracking."""
    ctx = _runtime_ctx(args)
    trainer_slugs = _iter_trainer_slug_candidates(args, trainer, ctx, extra_trainer_tags or ())
    auto: list[str] = ["easydel", "jax", *trainer_slugs]

    resolved_env_raw = (
        env_name
        if env_name is not None
        else (ctx.get("env_name") or getattr(trainer, "_eyvan_env_name", None) or getattr(args, "environment", None))
    )
    env_slug = extract_env_slug(resolved_env_raw)

    is_icepop = bool(getattr(args, "esurge_importance_sampling_correction", False))
    is_async_rl = bool(getattr(args, "async_mode", False)) or bool(getattr(args, "asynchronous_rollouts", False))
    is_rl = (
        any(slug in _EYVAN_RL_TRAINER_SLUGS for slug in trainer_slugs)
        or is_icepop
        or bool(env_slug)
        or (is_async_rl and any(hasattr(args, attr) for attr in ("num_generations", "advantage_estimator", "cliprange")))
    )
    if is_rl:
        auto.append("rl")
    if is_icepop:
        is_mode = getattr(args, "esurge_importance_sampling_mode", None)
        mode_slug = (
            _EYVAN_TAG_SLUG_UNSAFE_RE.sub("_", is_mode.strip().lower()).strip("._-")
            if isinstance(is_mode, str) and is_mode.strip()
            else ""
        )
        auto.append("kpop" if mode_slug.endswith("_kpop") else "icepop")
        if mode_slug:
            auto.append(mode_slug[:_EYVAN_MAX_TAG_LEN])
    if is_async_rl:
        auto.append("async_rl")
    if env_slug:
        auto.append(f"env:{env_slug}")

    beta = getattr(args, "beta", None)
    if _et.is_real_number(beta) and math.isfinite(float(beta)) and float(beta) > 0.0:
        auto.append("kl")

    lora_active, peft_active = _detect_peft_flags(args=args, trainer=trainer, model=model, ctx=ctx)
    if lora_active:
        auto.extend(("lora", "peft"))
    elif peft_active:
        auto.append("peft")

    inner_model = getattr(model, "model", model) if model is not None else None
    quant_method = (
        extract_quantization_method(getattr(args, "quantization_mode", None))
        or extract_quantization_method(getattr(args, "quantization_config", None))
        or (
            extract_quantization_method(getattr(getattr(inner_model, "config", None), "quantization_config", None))
            or extract_quantization_method(getattr(inner_model, "quantization_config", None))
            if inner_model is not None
            else None
        )
        or (ctx.get("quant_method") if isinstance(ctx.get("quant_method"), str) else None)
    )
    if quant_method:
        auto.append(f"quant:{quant_method}")

    model_slug = (
        extract_model_slug(None, model=inner_model, prefer_model_type=True)
        or (ctx.get("model_slug") if isinstance(ctx.get("model_slug"), str) else None)
        or extract_model_slug(getattr(args, "model_name", None), prefer_model_type=False)
    )
    if model_slug:
        auto.append(model_slug)

    auto.extend(detect_hardware_tags())
    user_tags = getattr(args, "eyvan_track_tags", None) if include_user_tags and args is not None else None
    return merge_tags(auto, user_tags)


# ---------------------------------------------------------------------------
# EasyDeL EyvanTracker subclass bound to TrainingArguments
# ---------------------------------------------------------------------------


class EyvanTracker(_CoreEyvanTracker):
    """EasyDeL ``TrainingArguments``-bound subclass of :class:`eyvan.track.EyvanTracker`."""

    def __init__(self, arguments: tp.Any) -> None:
        self._arguments = arguments
        super().__init__(read_array=safe_device_get)

    @classmethod
    def for_arguments(cls, arguments: tp.Any) -> EyvanTracker:
        """Return the canonical ``EyvanTracker`` bound to ``arguments``, creating it lazily."""
        if hasattr(arguments, "__dict__"):
            existing = arguments.__dict__.get("_eyvan_tracker")
            if isinstance(existing, cls) and existing._arguments is arguments:
                return existing
            tracker = cls(arguments)
            arguments.__dict__["_eyvan_tracker"] = tracker
            return tracker
        return cls(arguments)

    @property
    def arguments(self) -> tp.Any:
        return self._arguments

    @property
    def enabled(self) -> bool:
        args = self._arguments
        if (
            args is None
            or getattr(args, "performance_mode", False)
            or not getattr(args, "can_log_metrics", False)
            or (hasattr(args, "__dict__") and args.__dict__.get("_eyvan_init_failed", False))
        ):
            return False
        use_eyvan = getattr(args, "use_eyvan_track", None)
        if use_eyvan is not None:
            return bool(use_eyvan)
        uri = getattr(args, "eyvan_track_uri", None)
        if (isinstance(uri, str) and uri.strip()) or in_workload_env():
            return True
        return is_eyvan_auto_track_enabled() and _import_eyvan_track() is not None

    @property
    def run(self) -> tp.Any:
        args = self._arguments
        return args.__dict__.get("_eyvan_track_run") if args is not None and hasattr(args, "__dict__") else self._run

    @run.setter
    def run(self, value: tp.Any) -> None:
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            if value is None:
                args.__dict__.pop("_eyvan_track_run", None)
            else:
                args.__dict__["_eyvan_track_run"] = value
        self._run = value

    def _check_init_failed(self) -> bool:
        args = self._arguments
        return bool(args is not None and hasattr(args, "__dict__") and args.__dict__.get("_eyvan_init_failed", False))

    def _mark_init_failed(self) -> None:
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            args.__dict__["_eyvan_init_failed"] = True
        self._init_failed = True

    def _get_eyvan_track_module(self) -> tp.Any:
        eyvan_track = _import_eyvan_track()
        if eyvan_track is None:
            args = self._arguments
            if getattr(args, "use_eyvan_track", None) is True and not (
                hasattr(args, "__dict__") and args.__dict__.get("_eyvan_track_missing_warned")
            ):
                if hasattr(args, "__dict__"):
                    args.__dict__["_eyvan_track_missing_warned"] = True
                warnings.warn("You have set `use_eyvan_track=True` but `eyvan` is not installed.", stacklevel=2)
        return eyvan_track

    def _get_progress_reporter(self) -> tp.Callable[..., tp.Any] | None:
        eyvan = _import_eyvan()
        report_fn = getattr(eyvan, "report_progress", None) if eyvan is not None else None
        return report_fn if callable(report_fn) else None

    def _should_report_progress(self, log_as: str | None) -> bool:
        args = self._arguments
        return (
            log_as is None
            and bool(getattr(args, "eyvan_report_progress", True))
            and not getattr(args, "performance_mode", False)
        )

    def _is_rank_zero_for_progress(self) -> bool:
        return bool(_safe_call(lambda: getattr(self._arguments, "is_process_zero", False), False))

    def _resolve_progress_total_steps(self) -> int | None:
        args = self._arguments
        raw_total = getattr(args, "max_training_steps", None)
        if raw_total is None and hasattr(args, "__dict__"):
            raw_total = args.__dict__.get("_eyvan_total_steps")
        return raw_total

    def _resolve_kl_estimator(self, kl_estimator: str | None) -> str:
        return str(kl_estimator or getattr(self._arguments, "kl_estimator", "k3") or "k3")

    def _register_finalizer(self, run: tp.Any) -> None:
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            if (old := args.__dict__.pop("_eyvan_track_finalizer", None)) is not None:
                old.detach()
            args.__dict__["_eyvan_track_finalizer"] = weakref.finalize(args, close_eyvan_run, run)
        else:
            super()._register_finalizer(run)

    def _detach_finalizer(self) -> None:
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            if (fin := args.__dict__.pop("_eyvan_track_finalizer", None)) is not None:
                fin.detach()
        super()._detach_finalizer()

    def _preflight_store_writable(self, uri: str | None, *, project: str, org: str = "default") -> None:
        _ensure_local_eyvan_store_writable(uri, project=project, org=org)

    def _log_active_banner(self, name: tp.Any, run_id: tp.Any, store_root: tp.Any) -> None:
        logger.info(
            f"Eyvan tracking active: name={name} run_id={run_id} store={store_root} (view with `eyvan dashboard`)"
        )

    def _prepare_start_kwargs(
        self, *, trainer: tp.Any = None, model: tp.Any = None, env_name: str | None = None
    ) -> tuple[dict[str, tp.Any], bool, int]:
        args = self._arguments
        prefix = (getattr(args, "trainer_prefix", None) or "").strip()
        project = sanitize_slug(
            getattr(args, "eyvan_track_project", None) or (f"EasyDeL-{prefix}" if prefix else "easydel"),
            fallback="easydel",
        )
        raw_group = getattr(args, "eyvan_track_group", None)
        group = str(raw_group).strip()[:_EYVAN_MAX_NAME_LEN].strip() or None if raw_group is not None else None
        raw_uri = getattr(args, "eyvan_track_uri", None)
        uri = resolve_default_tracking_uri(
            explicit_uri=raw_uri if isinstance(raw_uri, str) else None, project=project, org="default"
        )
        flush_interval_s = float(getattr(args, "eyvan_track_flush_interval_s", 5.0))
        if not math.isfinite(flush_interval_s) or flush_interval_s <= 0:
            flush_interval_s = 5.0

        log_all_workers = bool(getattr(args, "log_all_workers", False))
        ranks = "all" if log_all_workers else "zero"
        environment = resolve_rank_environment(log_all_workers=log_all_workers)
        rank_num = effective_rank(environment)
        run_config = _safe_call(lambda: trainer_logging_config(args.to_dict()), None)

        start_kwargs: dict[str, tp.Any] = {
            "name": resolve_run_name(args, trainer=trainer, model=model),
            "project": project,
            "group": group,
            "tags": auto_detect_tags(args, trainer=trainer, model=model, env_name=env_name),
            "config": run_config,
            "uri": uri,
            "ranks": ranks,
            "episode_ranks": ranks,
            "flush_interval_s": flush_interval_s,
            "environment": environment,
        }
        for attr, key in (("eyvan_track_owner", "owner"), ("eyvan_track_experiment", "experiment")):
            raw = getattr(args, attr, None)
            if isinstance(raw, str) and (clean := sanitize_utf8_text(raw.strip(), _EYVAN_MAX_NAME_LEN).strip()):
                start_kwargs[key] = clean
        if (raw_vis := getattr(args, "eyvan_track_visibility", None)) is not None:
            if (clean_vis := normalize_visibility(raw_vis, field_name="eyvan_track_visibility")) is not None:
                start_kwargs["visibility"] = clean_vis
        return start_kwargs, (ranks == "all" or rank_num == 0), rank_num

    def bind_context(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: tp.Any = None,
        extra_trainer_tags: tp.Iterable[str] | None = None,
        auto_run_name: str | None = None,
    ) -> None:
        """Record lightweight trainer/model/env metadata without retaining object references."""
        args = self._arguments
        if args is None or not hasattr(args, "__dict__"):
            return
        ctx: dict[str, tp.Any] = dict(args.__dict__.get("_eyvan_runtime_context") or {})
        merged_extra = list(ctx.get("extra_trainer_tags") or ())
        for raw_tag in extra_trainer_tags or ():
            if (slug := normalize_trainer_slug(raw_tag)) and slug not in merged_extra:
                merged_extra.append(slug)
        if merged_extra:
            ctx["extra_trainer_tags"] = tuple(merged_extra)

        if trainer is not None and (tslug := normalize_trainer_slug(type(trainer).__name__)):
            ctx["trainer_slug"] = tslug
        lora_active, peft_active = _detect_peft_flags(trainer=trainer, model=model, ctx=ctx)
        if lora_active:
            ctx["lora_active"] = True
        if peft_active:
            ctx["peft_active"] = True

        if model is not None:
            inner = getattr(model, "model", model)
            if mslug := extract_model_slug(None, model=inner, prefer_model_type=True):
                ctx["model_slug"] = mslug
            qcfg = getattr(getattr(inner, "config", None), "quantization_config", None) or getattr(
                inner, "quantization_config", None
            )
            if qmethod := extract_quantization_method(qcfg):
                ctx["quant_method"] = qmethod

        if env_name is not None and (eslug := extract_env_slug(env_name)):
            ctx["env_name"] = eslug
        if ctx:
            args.__dict__["_eyvan_runtime_context"] = ctx
        if isinstance(auto_run_name, str) and auto_run_name.strip():
            args.__dict__["_eyvan_auto_run_name"] = auto_run_name.strip()

    @staticmethod
    def sync_wrapper_context(
        outer_cfg: tp.Any,
        inner_cfg: tp.Any,
        *,
        model: tp.Any = None,
        env_name: str | None = None,
        extra_trainer_tags: tp.Iterable[str] = (),
        trainer_slug: str | None = None,
    ) -> None:
        """Bind context onto an outer wrapper config and inner trainer config and synchronize auto run names."""
        for target in (outer_cfg, inner_cfg):
            if target is not None and callable(bind_fn := getattr(target, "_bind_eyvan_runtime_context", None)):
                bind_fn(model=model, env_name=env_name, extra_trainer_tags=extra_trainer_tags)

        inner_explicit = getattr(inner_cfg, "eyvan_track_name", None) or getattr(inner_cfg, "wandb_name", None)
        outer_explicit = getattr(outer_cfg, "eyvan_track_name", None) or getattr(outer_cfg, "wandb_name", None)
        if isinstance(inner_explicit, str) and inner_explicit.strip():
            return
        if isinstance(outer_explicit, str) and outer_explicit.strip():
            if hasattr(inner_cfg, "__dict__"):
                inner_cfg.__dict__["_eyvan_auto_run_name"] = outer_explicit.strip()
            return

        cached = (inner_cfg.__dict__.get("_eyvan_auto_run_name") if hasattr(inner_cfg, "__dict__") else None) or (
            outer_cfg.__dict__.get("_eyvan_auto_run_name") if hasattr(outer_cfg, "__dict__") else None
        )
        if not (isinstance(cached, str) and cached.strip()):
            resolved_model = getattr(inner_cfg, "model_name", None) or getattr(outer_cfg, "model_name", None)
            cached = resolve_run_name(outer_cfg, model_name=resolved_model, model=model, trainer_slug=trainer_slug)
        for cfg in (outer_cfg, inner_cfg):
            if hasattr(cfg, "__dict__"):
                cfg.__dict__["_eyvan_auto_run_name"] = cached

    def resolve_run_name(self, *, trainer: tp.Any = None, model: tp.Any = None, trainer_slug: str | None = None) -> str:
        """Resolve and cache the human-readable Eyvan run name for this tracker."""
        return resolve_run_name(self._arguments, trainer=trainer, model=model, trainer_slug=trainer_slug)

    def log_checkpoint(self, checkpoint_path: str, step: int, *, is_temporary: bool = False) -> None:
        if self._arguments is None or not getattr(self._arguments, "can_log_metrics", False):
            return
        super().log_checkpoint(checkpoint_path, step, is_temporary=is_temporary)

    def log_final_summary(
        self,
        *,
        output: tp.Any = None,
        final_step: tp.Any = None,
        checkpoint_path: str | None = None,
        final_eval_metrics: tp.Mapping[str, tp.Any] | None = None,
        run_exception: BaseException | None = None,
        stop_reason: str | None = None,
    ) -> None:
        """Record terminal EasyDeL trainer output, checkpoint, throughput, and eval summary."""
        if output is not None:
            if final_step is None and (state := getattr(output, "state", None)) is not None:
                final_step = getattr(state, "step", None)
            if checkpoint_path is None:
                checkpoint_path = getattr(output, "checkpoint_path", None)
        super().log_final_summary(
            final_step=final_step,
            checkpoint_path=checkpoint_path,
            final_eval_metrics=final_eval_metrics,
            stop_reason=stop_reason or (type(run_exception).__name__ if run_exception is not None else None),
        )

    def log_provider_episodes(
        self,
        *,
        host_versions: np.ndarray,
        host_rewards: np.ndarray,
        host_action_mask: np.ndarray,
        host_scores: np.ndarray | None = None,
        host_traj_ids: np.ndarray | None = None,
        learner_version: int | None = None,
        is_train: bool = True,
        env: str | None = None,
    ) -> int:
        """Emit per-row async rollout-provider episode records with policy/learner lag."""
        if not self.enabled:
            return 0
        mask_bool = np.asarray(host_action_mask, dtype=np.bool_)
        episode_returns = np.where(mask_bool, np.asarray(host_rewards, dtype=np.float32), 0.0).sum(axis=1)
        if host_scores is not None:
            scores_f32 = np.asarray(host_scores, dtype=np.float32).reshape(-1)
            episode_returns = episode_returns + np.where(mask_bool.any(axis=1), scores_f32, 0.0)
        episode_lengths = mask_bool.sum(axis=1).astype(np.int64)
        ep_kind = "train" if is_train else "eval"
        logged = 0
        for idx in range(int(host_versions.shape[0])):
            ret_val, ep_len, pver = float(episode_returns[idx]), int(episode_lengths[idx]), int(host_versions[idx])
            extra: dict[str, float] = {"action_tokens": float(ep_len)}
            if learner_version is not None:
                extra["policy_lag"] = float(learner_version - pver)
            if host_traj_ids is not None and idx < host_traj_ids.shape[0]:
                extra["trajectory_id"] = float(host_traj_ids[idx])
            if self._emit_episode(
                ret_val,
                ep_len,
                success=bool(np.isfinite(ret_val) and ret_val > 0.0),
                kind=ep_kind,
                env=env,
                policy_version=pver,
                learner_version=learner_version,
                step=learner_version,
                extra=extra,
            ):
                logged += 1
        return logged

    def _has_custom_args_hook(self, method_name: str) -> bool:
        args = self._arguments
        cls_method = getattr(type(args), method_name, None) if args is not None else None
        return callable(cls_method) and not getattr(cls_method, "_eyvan_tracker_delegate", False)

    def _call_args_hook(
        self, hook_name: str, label: str, fallback: tp.Callable[..., bool], *args: tp.Any, **kwargs: tp.Any
    ) -> bool:
        if self._has_custom_args_hook(hook_name):
            try:
                return bool(getattr(self._arguments, hook_name)(*args, **kwargs))
            except Exception as exc:
                logger.warning("Eyvan %s hook failed (%s): %s", label, type(exc).__name__, exc)
                return False
        return fallback(*args, **kwargs)

    def _emit_episode(self, ret: tp.Any, length: int | None = None, **kwargs: tp.Any) -> bool:
        return self._call_args_hook("log_eyvan_episode", "episode", self.log_episode, ret, length, **kwargs)

    def _emit_rollout(self, steps: tp.Any = None, **kwargs: tp.Any) -> bool:
        return self._call_args_hook("log_eyvan_rollout", "rollout", self.log_rollout, steps, **kwargs)

    def _emit_completions(self, prompt: str, responses: tp.Sequence[str], **kwargs: tp.Any) -> bool:
        return self._call_args_hook(
            "log_eyvan_completions", "completions", self.log_completions, prompt, responses, **kwargs
        )

    def _emit_histogram(self, key: str, values: tp.Any, **kwargs: tp.Any) -> bool:
        if self._has_custom_args_hook("log_eyvan_histogram"):
            try:
                arr = to_host_numpy_local_only(values)
                if arr is None or arr.size == 0:
                    return False
                return bool(self._arguments.log_eyvan_histogram(sanitize_key(key), arr.reshape(-1), **kwargs))
            except Exception as exc:
                logger.warning("Eyvan histogram hook %r failed (%s): %s", key, type(exc).__name__, exc)
                return False
        return self.log_histogram(key, values, **kwargs)


__all__ = (
    "EYVAN_CONFIG_FIELDS",
    "EYVAN_MAX_COMPLETION_GROUPS_PER_STEP",
    "EYVAN_MAX_GROUP_SIZE",
    "EYVAN_MAX_OBS_PREVIEW_CHARS",
    "EYVAN_MAX_ROLLOUTS_PER_STEP",
    "EYVAN_MAX_ROLLOUT_STEPS",
    "EYVAN_MAX_TEXT_LEN",
    "EYVAN_TABLE_MAX_COLUMNS",
    "EYVAN_TABLE_MAX_ROWS",
    "EyvanTracker",
    "TrackedEpisode",
    "TrackedTurn",
    "align_weighted_reward_components",
    "auto_detect_tags",
    "clear_eyvan_auto_caches",
    "clip_text",
    "close_eyvan_run",
    "coerce_int",
    "coerce_sequence",
    "compute_icepop_active_ratios",
    "compute_per_episode_kl",
    "detect_gcp_context",
    "detect_hardware_tags",
    "effective_rank",
    "encode_action_labels",
    "extract_env_slug",
    "extract_model_slug",
    "extract_quantization_method",
    "extract_step",
    "generate_run_name",
    "histogram_tuple_to_samples",
    "in_workload_env",
    "is_local_jax_array",
    "is_real_numeric_dtype",
    "merge_tags",
    "normalize_chip_generation",
    "normalize_meta_value",
    "normalize_rollout_actions",
    "normalize_trainer_slug",
    "normalize_visibility",
    "resolve_default_tracking_uri",
    "resolve_env_name",
    "resolve_rank_environment",
    "resolve_run_name",
    "safe_device_get",
    "sanitize_axes",
    "sanitize_extra",
    "sanitize_key",
    "sanitize_slug",
    "sanitize_tags",
    "sanitize_text_label",
    "sanitize_utf8_text",
    "select_rollout_sample_indices",
    "to_host_numpy",
    "to_host_numpy_local_only",
    "to_scalar",
)
