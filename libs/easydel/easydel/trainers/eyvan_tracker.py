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
"""EasyDeL + JAX adapter over :class:`eyvan.track.EyvanTracker`.

All framework-agnostic tracking primitives, sanitization, axis bookkeeping, and
single-turn / multi-turn RL telemetry live in :mod:`eyvan.track._tracker` so any
framework or standalone script can reuse them directly.

This thin module binds :class:`eyvan.track.EyvanTracker` to EasyDeL's
:class:`~easydel.trainers.TrainingArguments` and JAX runtime:

* JAX-safe local-only host materialization (zero cross-host collectives inside
  rank-0 blocks, ``jnp.bfloat16`` conversion, and safe sharded-array checks).
* Multi-host GCE TPU ``jax.process_index() == 0`` rank alignment so the true
  JAX rank-0 host is never silenced under ``ranks="zero"``.
* EasyDeL-specific auto run-naming and trainer / model / LoRA / quantization /
  hardware auto-tagging.
* Full backward-compatible interop with ``TrainingArguments`` subclass hooks.
"""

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
from eyvan.track import (
    EyvanTracker as _CoreEyvanTracker,
)
from eyvan.track import (
    TrackedEpisode,
    TrackedTurn,
    normalize_visibility,
)
from eyvan.track import _tracker as _et
from eyvan.track import (
    close_run as close_eyvan_run,
)
from jax import numpy as jnp

from easydel.utils.eyvan_helpers import (
    _ensure_local_eyvan_store_writable,
    is_eyvan_auto_track_enabled,
)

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

_EYVAN_NAME_ADJECTIVES: tuple[str, ...] = (
    "agate",
    "amber",
    "arctic",
    "astral",
    "azure",
    "brisk",
    "cedar",
    "cobalt",
    "coral",
    "crisp",
    "crimson",
    "dawn",
    "dusk",
    "emerald",
    "feral",
    "flint",
    "frost",
    "gilded",
    "glacier",
    "golden",
    "granite",
    "harbor",
    "ivory",
    "jade",
    "keen",
    "lively",
    "lunar",
    "marble",
    "misty",
    "noble",
    "obsidian",
    "ochre",
    "opal",
    "pine",
    "polar",
    "quartz",
    "quiet",
    "radiant",
    "rapid",
    "scarlet",
    "silver",
    "solar",
    "steady",
    "storm",
    "swift",
    "velvet",
    "vivid",
    "zephyr",
)
_EYVAN_NAME_NOUNS: tuple[str, ...] = (
    "badger",
    "beacon",
    "bison",
    "canyon",
    "comet",
    "condor",
    "coyote",
    "crane",
    "crest",
    "drift",
    "eagle",
    "falcon",
    "fjord",
    "forge",
    "fox",
    "grove",
    "hawk",
    "heron",
    "horizon",
    "ibex",
    "kestrel",
    "lantern",
    "lynx",
    "meadow",
    "mesa",
    "nebula",
    "orbit",
    "osprey",
    "otter",
    "owl",
    "peak",
    "phoenix",
    "pioneer",
    "plume",
    "puma",
    "quasar",
    "raven",
    "ridge",
    "river",
    "spark",
    "sparrow",
    "summit",
    "swift",
    "tiger",
    "trail",
    "vector",
    "wolf",
    "wren",
)
_EYVAN_GENERIC_MODEL_NAMES: frozenset[str] = frozenset(
    {
        "",
        "auto",
        "base",
        "base-trainer",
        "base_trainer",
        "basetrainer",
        "default",
        "easydel",
        "easydel-model",
        "easydel_model",
        "model",
        "module",
        "none",
        "trainer",
        "unknown",
        "unnamed",
    }
)
_EYVAN_GENERIC_TRAINER_SLUGS: frozenset[str] = frozenset(
    {
        "",
        "base",
        "base_trainer",
        "basetrainer",
        "default",
        "none",
        "trainer",
        "training",
        "training_arguments",
        "trainingarguments",
    }
)
_EYVAN_TRAINER_ALIASES: dict[str, str] = {
    "agent_flow": "agentflow",
    "agent-flow": "agentflow",
    "agentflow": "agentflow",
    "agentic_moshpit": "agentic_moshpit",
    "agentic-moshpit": "agentic_moshpit",
    "agenticmoshpit": "agentic_moshpit",
    "async_grpo": "async_grpo",
    "asyncgrpo": "async_grpo",
    "bco": "bco",
    "compaction_rl": "compaction_rl",
    "compactionrl": "compaction_rl",
    "cpo": "cpo",
    "distillation": "distillation",
    "dpo": "dpo",
    "dppo": "dppo",
    "embedding": "embedding",
    "esurge": "esurge",
    "gdpo": "gdpo",
    "gfpo": "gfpo",
    "gkd": "gkd",
    "gmpo": "gmpo",
    "gold": "gold",
    "grpo": "grpo",
    "grpo_replay_buffer": "grpo_replay_buffer",
    "grpo_with_replay_buffer": "grpo_replay_buffer",
    "grpowithreplaybuffer": "grpo_replay_buffer",
    "gspo": "gspo",
    "gspo_token": "gspo_token",
    "gspotoken": "gspo_token",
    "kto": "kto",
    "minillm": "minillm",
    "nash_md": "nash_md",
    "nashmd": "nash_md",
    "nemo_gym": "nemo_gym",
    "nemogym": "nemo_gym",
    "on_policy_distillation": "on_policy_distillation",
    "onpolicydistillation": "on_policy_distillation",
    "online_actor_critic": "online_rl",
    "online_dpo": "online_dpo",
    "online_rl": "online_rl",
    "onlinedpo": "online_dpo",
    "onlinerl": "online_rl",
    "orpo": "orpo",
    "papo": "papo",
    "ppo": "ppo",
    "prm": "prm",
    "reinforce_plus_plus": "reinforce_plus_plus",
    "reinforceplusplus": "reinforce_plus_plus",
    "reward": "reward",
    "rloo": "rloo",
    "rlvr": "rlvr",
    "sao": "sao",
    "sdft": "sdft",
    "sdpo": "sdpo",
    "self_distillation": "sdft",
    "selfdistillation": "sdft",
    "seq_kd": "seq_kd",
    "seqkd": "seq_kd",
    "sft": "sft",
    "sparse_distillation": "sparse_distillation",
    "speculative_decoding": "speculative_decoding",
    "ssd": "ssd",
    "tpo": "tpo",
    "vapo": "vapo",
    "xpo": "xpo",
}
_EYVAN_RL_TRAINER_SLUGS: frozenset[str] = frozenset(
    {
        "agentflow",
        "agentic_moshpit",
        "async_grpo",
        "compaction_rl",
        "dppo",
        "gdpo",
        "gfpo",
        "gmpo",
        "grpo",
        "grpo_replay_buffer",
        "gspo",
        "gspo_token",
        "minillm",
        "nash_md",
        "nemo_gym",
        "online_dpo",
        "online_rl",
        "papo",
        "ppo",
        "reinforce_plus_plus",
        "rloo",
        "rlvr",
        "sao",
        "sdpo",
        "tpo",
        "vapo",
        "xpo",
    }
)


# ---------------------------------------------------------------------------
# Lazy import hooks (overridable by tests) and JAX host-array helpers
# ---------------------------------------------------------------------------


def _import_eyvan():
    """Lazily import ``eyvan`` when installed, returning ``None`` if absent."""
    try:
        import eyvan
    except ImportError:
        return None
    return eyvan


def _import_eyvan_track():
    """Lazily import ``eyvan.track`` when installed, returning ``None`` if absent."""
    try:
        import eyvan.track as eyvan_track
    except ImportError:
        return None
    return eyvan_track


def _import_eyvan_storage():
    """Lazily import ``eyvan.storage`` when installed, returning ``None`` if absent."""
    try:
        import eyvan.storage as eyvan_storage
    except ImportError:
        return None
    return eyvan_storage


def clear_eyvan_auto_caches() -> None:
    """Clear process-level Eyvan auto-detection caches (used by tests)."""
    _et.clear_auto_caches()


def detect_gcp_context() -> tp.Any:
    """Safely fetch and cache ``eyvan.storage.detect_gcp_context()`` without raising."""
    return _et.detect_gcp_context(storage_loader=_import_eyvan_storage)


def resolve_default_tracking_uri(
    *,
    explicit_uri: str | None,
    project: str,
    org: str = "default",
) -> str | None:
    """Resolve the Eyvan tracking store URI with zero-config default bucket discovery."""
    return _et.resolve_default_tracking_uri(
        explicit_uri=explicit_uri,
        project=project,
        org=org,
        storage_loader=_import_eyvan_storage,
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
        sharding = getattr(value, "sharding", None)
        return bool(getattr(sharding, "has_addressable_devices", True))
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
    """Convert an array to host NumPy without invoking any cross-host collective.

    Safe to call inside rank-0-only blocks (never calls ``process_allgather``).
    Returns ``None`` if ``arr`` is sharded across hosts or has a non-real numeric
    (e.g. complex) dtype.
    """
    if arr is None:
        return None
    ok, host_raw = safe_device_get(arr)
    if not ok or host_raw is None:
        return None
    host = np.asarray(host_raw)
    if not is_real_numeric_dtype(host.dtype):
        return None
    if host.dtype == jnp.bfloat16:
        host = host.astype(np.float32)
    return host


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
            key: trainer_logging_config(item)
            for key, item in value.items()
            if key not in {"esurge_distributed_auth_token", "distributed_auth_token"}
        }
    if isinstance(value, (list, tuple)):
        return [trainer_logging_config(item) for item in value]
    return value


def sanitize_slug(value: tp.Any, fallback: str = "easydel") -> str:
    """Sanitize a project or scope identifier to Eyvan's slug format (defaulting to ``"easydel"``)."""
    return _et.sanitize_slug(value, fallback=fallback)


def sanitize_tags(tags: tp.Iterable[tp.Any] | None) -> tuple[str, ...]:
    """Merge default EasyDeL tags with user tags within Eyvan's tag limits."""
    return _et.sanitize_tags(tags, default_tags=_EYVAN_DEFAULT_TAGS)


def to_scalar(value: tp.Any) -> tuple[bool, float]:
    """Extract a Python float from a scalar or 0-d/size-1 JAX/NumPy array without collectives."""
    return _et.to_scalar(value, read_array=safe_device_get)


def coerce_int(
    value: tp.Any,
    *,
    minimum: int | None = None,
    maximum: int = _et.MAX_INT64,
    clamp_min: bool = False,
    allow_float_round: bool = False,
) -> int | None:
    """Coerce a Python/NumPy/JAX scalar into a bounded int without collectives."""
    return _et.coerce_int(
        value,
        minimum=minimum,
        maximum=maximum,
        clamp_min=clamp_min,
        allow_float_round=allow_float_round,
        read_array=safe_device_get,
    )


def coerce_sequence(value: tp.Any) -> list[tp.Any] | None:
    """Coerce an array or sequence into a Python list without collectives."""
    return _et.coerce_sequence(value, read_array=safe_device_get)


def normalize_meta_value(value: tp.Any) -> tp.Any:
    """Convert JAX/NumPy scalars and arrays into host-native JSON-friendly values."""
    return _et.normalize_meta_value(value, read_array=safe_device_get)


def sanitize_axes(axes: tp.Mapping[str, tp.Any] | None) -> dict[str, float] | None:
    """Sanitize extra Eyvan x-axes using JAX-safe local reads."""
    return _et.sanitize_axes(axes, read_array=safe_device_get)


def sanitize_extra(extra: tp.Mapping[str, tp.Any] | None) -> dict[str, float] | None:
    """Sanitize episode ``extra`` fields using JAX-safe local reads."""
    return _et.sanitize_extra(extra, read_array=safe_device_get)


def normalize_rollout_actions(
    raw_actions: list[tp.Any],
    raw_action_names: list[tp.Any] | None,
) -> tuple[list[int | None], list[str] | None]:
    """Normalize rollout actions using JAX-safe local reads."""
    return _et.normalize_rollout_actions(raw_actions, raw_action_names, read_array=safe_device_get)


def histogram_tuple_to_samples(
    bin_counts: tp.Any,
    bin_edges: tp.Any,
    *,
    max_samples: int = _et.HISTOGRAM_MAX_SAMPLES,
) -> np.ndarray:
    """Convert pre-binned ``(bin_counts, bin_edges)`` to a bounded host float64 NumPy array."""
    samples = _et.histogram_tuple_to_samples(
        bin_counts,
        bin_edges,
        max_samples=max_samples,
        read_array=safe_device_get,
    )
    return np.asarray(samples, dtype=np.float64)


def compute_icepop_active_ratios(
    is_ratio_np: tp.Any,
    active_mask: tp.Any,
) -> tuple[np.ndarray, float, float, float]:
    """Compute IcePop / IS ratio statistics over active action tokens (``active_mask > 0``)."""
    active, ratio_mean, ratio_max, masked_frac = _et.compute_icepop_active_ratios(
        is_ratio_np,
        active_mask,
        read_array=safe_device_get,
    )
    return np.asarray(active, dtype=np.float32), ratio_mean, ratio_max, masked_frac


def compute_per_episode_kl(
    policy_logps: tp.Any,
    ref_logps: tp.Any,
    active_mask: tp.Any,
    kl_estimator: str = "k3",
) -> list[float | None]:
    """Compute per-episode mean KL over active action tokens in float64."""
    return _et.compute_per_episode_kl(
        policy_logps,
        ref_logps,
        active_mask,
        kl_estimator=kl_estimator,
        read_array=safe_device_get,
    )


def align_weighted_reward_components(
    group_totals: tp.Any,
    rewards_pf_slice: tp.Any,
    reward_names: tp.Sequence[str],
    weights_np: tp.Any,
) -> tp.Any:
    """Return weighted per-component rewards dict when components sum to ``group_totals``, else ``group_totals``."""
    return _et.align_weighted_reward_components(
        group_totals,
        rewards_pf_slice,
        reward_names,
        weights_np,
        read_array=safe_device_get,
    )


# ---------------------------------------------------------------------------
# Multi-host GCE TPU rank alignment
# ---------------------------------------------------------------------------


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
    try:
        return max(0, int(jax.process_index()))
    except Exception:
        return 0


def resolve_rank_environment(*, log_all_workers: bool = False) -> dict[str, str] | None:
    """Return an environment copy aligning Eyvan's tracking rank with ``jax.process_index()``.

    Never mutates ``os.environ``. On multi-host clusters (including GCE TPU slices
    where libtpu assigns ``jax.process_index() == 0`` by torus coordinates rather
    than VM ordinal ``w-0``), aligns the sole ``jax.process_index() == 0`` logger
    host to rank ``0`` when ``log_all_workers=False`` so it does not become a
    silent no-op writer under ``eyvan.track.start(ranks="zero")``.
    """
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
            try:
                is_multihost = int(jax.process_count()) > 1
            except Exception:
                is_multihost = False
            if is_gcetpu or is_multihost:
                env = dict(os.environ)
                env["EYVAN_DISTRIBUTED_PROCESS_ID"] = "0"
                env["JAX_PROCESS_ID"] = "0"
                return env
        return None
    if proc_idx <= 0:
        return None
    env = dict(os.environ)
    env["JAX_PROCESS_ID"] = str(proc_idx)
    return env


# ---------------------------------------------------------------------------
# EasyDeL auto-naming and auto-tagging helpers
# ---------------------------------------------------------------------------


def _camel_to_snake(text: str) -> str:
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    step2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1)
    return step2.lower()


def normalize_trainer_slug(raw: tp.Any) -> str | None:
    """Normalize a trainer prefix, class name, or config name to a concise lowercase slug."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    for suffix in ("Trainer", "Config", "Arguments"):
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text[: -len(suffix)]
    compact_key = re.sub(r"[^a-z0-9]+", "", text.lower())
    if compact_key in _EYVAN_TRAINER_ALIASES:
        return _EYVAN_TRAINER_ALIASES[compact_key]
    snake = _camel_to_snake(text)
    snake = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("_", snake)
    snake = re.sub(r"_+", "_", snake).strip("._-")
    if snake in _EYVAN_TRAINER_ALIASES:
        return _EYVAN_TRAINER_ALIASES[snake]
    if not snake or snake in _EYVAN_GENERIC_TRAINER_SLUGS or compact_key in _EYVAN_GENERIC_TRAINER_SLUGS:
        return None
    return snake[:_EYVAN_MAX_TAG_LEN]


def extract_model_slug(
    model_name: tp.Any = None,
    *,
    model: tp.Any = None,
    prefer_model_type: bool = True,
    for_run_name: bool = False,
) -> str | None:
    """Extract a clean lowercase model slug from ``model`` or ``model_name``, skipping generic placeholders."""
    candidates: list[str] = []
    if model is not None:
        inner_model = getattr(model, "model", model)
        model_cfg = getattr(inner_model, "config", None)
        model_type = getattr(model_cfg, "model_type", None) if model_cfg is not None else None
        if isinstance(model_type, str) and model_type.strip():
            candidates.append(model_type.strip())
        internal_type = getattr(inner_model, "_model_type", None)
        if isinstance(internal_type, str) and internal_type.strip():
            candidates.append(internal_type.strip())

    name_candidate: str | None = None
    if isinstance(model_name, str) and model_name.strip():
        raw_name = model_name.strip().rstrip("/")
        segments = [seg for seg in raw_name.replace("\\", "/").split("/") if seg and not seg.endswith(":")]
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
            slug = _EYVAN_NAME_TOKEN_UNSAFE_RE.sub("-", lower)
            slug = re.sub(r"-{2,}", "-", slug).strip(".-")
        else:
            slug = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", lower)
            slug = re.sub(r"-{2,}", "-", slug).strip("._-")
        if not slug or slug in _EYVAN_GENERIC_MODEL_NAMES:
            continue
        return slug[:_EYVAN_MAX_TAG_LEN]
    return None


def resolve_env_name(spec: tp.Any, fallback: str = "agent_flow") -> str:
    """Resolve a clean 1..128 character Eyvan environment name from ``spec``."""
    candidate: str | None = None
    explicit = getattr(spec, "environment_name", None)
    if isinstance(explicit, str) and explicit.strip():
        candidate = explicit.strip()
    elif isinstance(spec, str):
        candidate = spec.strip()
    elif isinstance(spec, collections.abc.Mapping):
        raw = spec.get("name") or spec.get("type")
        if isinstance(raw, str):
            candidate = raw.strip()
    elif isinstance(spec, type):
        candidate = spec.__name__
    elif isinstance(spec, functools.partial):
        fn_name = getattr(spec.func, "__name__", None)
        if isinstance(fn_name, str) and fn_name and fn_name != "<lambda>" and not fn_name.startswith("_"):
            candidate = fn_name
    elif callable(spec):
        fn_name = getattr(spec, "__name__", None)
        if isinstance(fn_name, str) and fn_name and fn_name != "<lambda>" and not fn_name.startswith("_"):
            candidate = fn_name
    elif spec is not None:
        cls_name = type(spec).__name__
        if cls_name and cls_name not in {"function", "method", "builtin_function_or_method"}:
            candidate = cls_name
    resolved = (candidate or fallback).strip()
    return (resolved or fallback)[:_EYVAN_MAX_ENV_LEN]


def extract_env_slug(env_name: tp.Any) -> str | None:
    """Normalize an environment identifier into a compact lowercase tag slug."""
    if env_name is None:
        return None
    raw: str | None = None
    explicit = getattr(env_name, "environment_name", None)
    if isinstance(explicit, str) and explicit.strip():
        raw = explicit.strip()
    elif isinstance(env_name, str):
        raw = env_name.strip()
    elif isinstance(env_name, collections.abc.Mapping):
        val = env_name.get("name") or env_name.get("type")
        if isinstance(val, str):
            raw = val.strip()
    elif isinstance(env_name, type):
        raw = env_name.__name__
    elif isinstance(env_name, functools.partial):
        fn_name = getattr(env_name.func, "__name__", None)
        if isinstance(fn_name, str) and fn_name != "<lambda>":
            raw = fn_name
    elif callable(env_name):
        fn_name = getattr(env_name, "__name__", None)
        if isinstance(fn_name, str) and fn_name != "<lambda>":
            raw = fn_name
    if not raw:
        return None
    slug = _camel_to_snake(raw.lstrip("_"))
    slug = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("_", slug)
    slug = re.sub(r"_+", "_", slug).strip("._-")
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
    if isinstance(obj, collections.abc.Mapping):
        for key in ("quant_method", "quant_type", "quant_dtype", "quantization_type", "mode", "method"):
            val = obj.get(key)
            if val is not None:
                found = extract_quantization_method(val)
                if found:
                    return found
        return None
    for attr in ("quant_method", "quant_type", "quant_dtype", "quantization_type", "mode", "method"):
        val = getattr(obj, attr, None)
        if val is not None:
            found = extract_quantization_method(val)
            if found:
                return found
    return None


def normalize_chip_generation(
    device_kind: str | None,
    accelerator_type: str | None = None,
) -> str | None:
    """Normalize a JAX ``device_kind`` or GCP ``accelerator_type`` into a concise chip generation tag."""
    for raw in (device_kind, accelerator_type):
        if not isinstance(raw, str) or not raw.strip():
            continue
        text = raw.strip().lower()
        if text in {"cpu", "host"}:
            continue
        if "v6e" in text or "v6 lite" in text or "v6_lite" in text or "v6lite" in text or "trillium" in text:
            return "v6e"
        if "v5e" in text or "v5 lite" in text or "v5_lite" in text or "v5lite" in text:
            return "v5e"
        if "v5p" in text:
            return "v5p"
        if "tpu" in text and re.search(r"\bv5(?:\b|[-_])", text):
            return "v5p"
        gpu_match = _EYVAN_GPU_CHIP_RE.search(text)
        if gpu_match is not None:
            return gpu_match.group(1)
        rtx_match = _EYVAN_RTX_CHIP_RE.search(text)
        if rtx_match is not None:
            return "rtx" + re.sub(r"[\s_-]+", "", rtx_match.group(1))
        if "tpu" in text or re.match(r"^v\d+[a-z]?-\d+$", text):
            tpu_match = _EYVAN_TPU_GEN_RE.search(text)
            if tpu_match is not None:
                return f"v{tpu_match.group(1)}"
    return None


def detect_hardware_tags() -> tuple[str, ...]:
    """Detect metadata-only hardware, topology, and GCP region tags without JAX collectives or compiles."""
    tags: list[str] = []
    platform: str | None = None
    total_devices = 0
    local_devices = 0
    process_count = 1
    device_kind: str | None = None

    try:
        raw_backend = str(jax.default_backend()).strip().lower()
        if raw_backend in {"cuda", "rocm", "gpu"}:
            platform = "gpu"
        elif raw_backend in {"tpu", "cpu"}:
            platform = raw_backend
        elif raw_backend:
            platform = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", raw_backend).strip("._-") or None
    except Exception:
        platform = None

    try:
        total_devices = max(0, int(jax.device_count()))
    except Exception:
        total_devices = 0
    try:
        local_devices = max(0, int(jax.local_device_count()))
    except Exception:
        local_devices = 0
    try:
        process_count = max(1, int(jax.process_count()))
    except Exception:
        process_count = 1
    try:
        local_devs = jax.local_devices()
        if local_devs:
            kind = getattr(local_devs[0], "device_kind", None)
            if isinstance(kind, str) and kind.strip():
                device_kind = kind.strip()
    except Exception:
        device_kind = None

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
            if isinstance(raw_zone, str) and raw_zone.strip():
                zone_match = _EYVAN_GCP_ZONE_RE.match(raw_zone.strip().lower())
                if zone_match is not None:
                    raw_region = zone_match.group(1)
        if isinstance(raw_region, str) and raw_region.strip():
            region_slug = _EYVAN_TAG_SLUG_UNSAFE_RE.sub("-", raw_region.strip().lower()).strip("._-")
            if region_slug:
                tags.append(region_slug[:_EYVAN_MAX_TAG_LEN])

    return tuple(dict.fromkeys(tags))


def _fallback_generate_run_name(*, prefix: str | None = None, seed: int | None = None) -> str:
    rng = random.Random(seed) if seed is not None else _EYVAN_SYSTEM_RANDOM
    adj = rng.choice(_EYVAN_NAME_ADJECTIVES)
    noun = rng.choice(_EYVAN_NAME_NOUNS)
    num = rng.randint(1, 99)
    suffix = f"{adj}-{noun}-{num}"
    if prefix:
        clean_prefix = _EYVAN_NAME_TOKEN_UNSAFE_RE.sub("-", str(prefix).strip().lower())
        clean_prefix = re.sub(r"-{2,}", "-", clean_prefix).strip(".-")
        if clean_prefix:
            max_prefix = _EYVAN_MAX_AUTO_NAME_LEN - len(suffix) - 1
            if max_prefix > 0:
                clipped = clean_prefix[:max_prefix].rstrip(".-")
                if clipped:
                    return f"{clipped}-{suffix}"
    return suffix[:_EYVAN_MAX_AUTO_NAME_LEN]


def generate_run_name(*, prefix: str | None = None, seed: int | None = None) -> str:
    """Generate a readable W&B-style run name (<=64 chars) via ``eyvan.track.generate_run_name`` or stdlib fallback."""
    clean_prefix: str | None = None
    if prefix:
        norm = _EYVAN_NAME_TOKEN_UNSAFE_RE.sub("-", str(prefix).strip().lower())
        norm = re.sub(r"-{2,}", "-", norm).strip(".-")
        if norm:
            clean_prefix = norm[:36].rstrip(".-") or None

    eyvan_track = _import_eyvan_track()
    gen_fn = getattr(eyvan_track, "generate_run_name", None) if eyvan_track is not None else None
    if callable(gen_fn):
        try:
            generated = gen_fn(prefix=clean_prefix, seed=seed) if seed is not None else gen_fn(prefix=clean_prefix)
            if isinstance(generated, str):
                candidate = generated.strip()
                if candidate:
                    if len(candidate) <= _EYVAN_MAX_AUTO_NAME_LEN:
                        return candidate
                    if clean_prefix and candidate.startswith(f"{clean_prefix}-"):
                        tail = candidate[len(clean_prefix) + 1 :]
                        budget = _EYVAN_MAX_AUTO_NAME_LEN - len(tail) - 1
                        if budget > 0:
                            clipped_prefix = clean_prefix[:budget].rstrip(".-")
                            if clipped_prefix:
                                return f"{clipped_prefix}-{tail}"
                        return tail[:_EYVAN_MAX_AUTO_NAME_LEN].strip(".-") or "easydel-run"
                    return candidate[:_EYVAN_MAX_AUTO_NAME_LEN].rstrip(".-") or "easydel-run"
        except Exception:
            pass
    return _fallback_generate_run_name(prefix=clean_prefix, seed=seed)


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
    raw_explicit = explicit_name if explicit_name is not None else getattr(args, "eyvan_track_name", None)
    if isinstance(raw_explicit, str) and raw_explicit.strip():
        return sanitize_utf8_text(raw_explicit.strip(), _EYVAN_MAX_NAME_LEN).strip() or "easydel-run"

    raw_wandb = wandb_name if wandb_name is not None else getattr(args, "wandb_name", None)
    if isinstance(raw_wandb, str) and raw_wandb.strip():
        return sanitize_utf8_text(raw_wandb.strip(), _EYVAN_MAX_NAME_LEN).strip() or "easydel-run"

    if args is not None and seed is None and hasattr(args, "__dict__"):
        cached = args.__dict__.get("_eyvan_auto_run_name")
        if isinstance(cached, str) and cached.strip():
            return cached

    ctx = args.__dict__.get("_eyvan_runtime_context", {}) if args is not None and hasattr(args, "__dict__") else {}
    resolved_model_name = model_name if model_name is not None else getattr(args, "model_name", None)
    model_token = extract_model_slug(
        resolved_model_name,
        model=model,
        prefer_model_type=False,
        for_run_name=True,
    )
    if not model_token:
        ctx_model_slug = ctx.get("model_slug")
        if isinstance(ctx_model_slug, str) and ctx_model_slug:
            model_token = _EYVAN_NAME_TOKEN_UNSAFE_RE.sub("-", ctx_model_slug.lower()).strip(".-") or None

    resolved_trainer_token: str | None = None
    for candidate in (
        trainer_slug,
        *(ctx.get("extra_trainer_tags") or ()),
        ctx.get("trainer_slug"),
        getattr(args, "trainer_prefix", None),
        type(trainer).__name__ if trainer is not None else None,
        type(args).__name__ if args is not None else None,
    ):
        slug = normalize_trainer_slug(candidate)
        if slug:
            resolved_trainer_token = slug.replace("_", "-")
            break

    prefix_parts: list[str] = []
    if model_token:
        prefix_parts.append(model_token[:20].rstrip(".-"))
    if resolved_trainer_token and resolved_trainer_token not in prefix_parts:
        prefix_parts.append(resolved_trainer_token[:16].rstrip(".-"))
    prefix = "-".join(part for part in prefix_parts if part) or None

    generated = generate_run_name(prefix=prefix, seed=seed)
    if args is not None and seed is None and hasattr(args, "__dict__"):
        args.__dict__["_eyvan_auto_run_name"] = generated
    return generated


def merge_tags(
    auto_tags: tp.Iterable[tp.Any] | None,
    user_tags: tp.Iterable[tp.Any] | None,
) -> tuple[str, ...]:
    """Merge auto-detected and user tags cleanly within Eyvan's 64-tag / 64-char limits."""

    def _clean(items: tp.Iterable[tp.Any] | None) -> list[str]:
        out: list[str] = []
        seen_local: set[str] = set()
        for raw in items or ():
            if raw is None:
                continue
            tag = sanitize_utf8_text(str(raw).strip(), _EYVAN_MAX_TAG_LEN).strip()
            if not tag or tag in seen_local:
                continue
            seen_local.add(tag)
            out.append(tag)
        return out

    clean_user = _clean(user_tags)[:_EYVAN_MAX_TAGS]
    clean_auto = _clean(auto_tags)
    user_set = set(clean_user)
    auto_only = [tag for tag in clean_auto if tag not in user_set]

    auto_budget = max(0, _EYVAN_MAX_TAGS - len(clean_user))
    kept_auto = set(auto_only[:auto_budget])
    seen: set[str] = set()
    merged: list[str] = []
    for tag in (*clean_auto, *clean_user):
        if tag in seen:
            continue
        if tag not in user_set and tag not in kept_auto:
            continue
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
    ctx = args.__dict__.get("_eyvan_runtime_context", {}) if args is not None and hasattr(args, "__dict__") else {}
    auto: list[str] = ["easydel", "jax"]

    trainer_slugs: list[str] = []
    for candidate in (
        *(extra_trainer_tags or ()),
        *(ctx.get("extra_trainer_tags") or ()),
        ctx.get("trainer_slug"),
        getattr(args, "trainer_prefix", None),
        type(trainer).__name__ if trainer is not None else None,
        type(args).__name__ if args is not None else None,
    ):
        slug = normalize_trainer_slug(candidate)
        if slug and slug not in trainer_slugs:
            trainer_slugs.append(slug)
    auto.extend(trainer_slugs)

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
    if _et.is_real_number(beta):
        beta_f = float(beta)
        if math.isfinite(beta_f) and beta_f > 0.0:
            auto.append("kl")

    lora_active = bool(ctx.get("lora_active", False))
    peft_active = bool(ctx.get("peft_active", False))
    inner_model = getattr(model, "model", model) if model is not None else None
    if inner_model is not None and bool(getattr(inner_model, "lora_is_enabled", False)):
        lora_active = True
    if trainer is not None and bool(getattr(trainer, "lora_is_enabled", False)):
        lora_active = True
    trainable_selector = getattr(args, "trainable_selector", None)
    if isinstance(trainable_selector, str) and "lora" in trainable_selector.lower():
        lora_active = True
    elif isinstance(trainable_selector, collections.abc.Iterable) and not isinstance(trainable_selector, (str, bytes)):
        for sel in trainable_selector:
            sel_text = getattr(sel, "__name__", str(sel)).lower()
            if "lora" in sel_text:
                lora_active = True
                break
    if getattr(args, "lora_config", None) is not None or bool(getattr(args, "use_lora", False)):
        lora_active = True
    peft_cfg = getattr(args, "peft_config", None) or getattr(trainer, "peft_config", None)
    if peft_cfg is not None:
        peft_active = True
        if "lora" in type(peft_cfg).__name__.lower() or "lora" in str(getattr(peft_cfg, "peft_type", "")).lower():
            lora_active = True
    if lora_active:
        auto.append("lora")
        auto.append("peft")
    elif peft_active:
        auto.append("peft")

    quant_method = (
        extract_quantization_method(getattr(args, "quantization_mode", None))
        or extract_quantization_method(getattr(args, "quantization_config", None))
        or extract_quantization_method(
            getattr(getattr(inner_model, "config", None), "quantization_config", None)
            if inner_model is not None
            else None
        )
        or extract_quantization_method(
            getattr(inner_model, "quantization_config", None) if inner_model is not None else None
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
    """EasyDeL ``TrainingArguments``-bound subclass of :class:`eyvan.track.EyvanTracker`.

    Inherits all tracking primitives, axis accumulators, sanitization, and
    single-turn / multi-turn RL telemetry from :class:`eyvan.track.EyvanTracker`
    while plugging in JAX local-only array reads, GCE TPU multi-host rank-0
    alignment, EasyDeL auto-naming/auto-tagging, and ``TrainingArguments`` hook
    compatibility.
    """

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
        """Return the associated :class:`TrainingArguments` instance."""
        return self._arguments

    @property
    def enabled(self) -> bool:
        """Whether Eyvan experiment tracking is active for this EasyDeL process."""
        args = self._arguments
        if args is None:
            return False
        if getattr(args, "performance_mode", False):
            return False
        if not getattr(args, "can_log_metrics", False):
            return False
        if hasattr(args, "__dict__") and args.__dict__.get("_eyvan_init_failed", False):
            return False
        use_eyvan = getattr(args, "use_eyvan_track", None)
        if use_eyvan is False:
            return False
        if use_eyvan is True:
            return True
        uri = getattr(args, "eyvan_track_uri", None)
        if isinstance(uri, str) and uri.strip():
            return True
        if in_workload_env():
            return True
        if not is_eyvan_auto_track_enabled():
            return False
        return _import_eyvan_track() is not None

    @property
    def run(self) -> tp.Any:
        """Return the cached Eyvan ``Run`` handle stored on ``arguments`` without lazy startup."""
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            return args.__dict__.get("_eyvan_track_run")
        return self._run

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
                warnings.warn(
                    "You have set `use_eyvan_track=True` but `eyvan` is not installed.",
                    stacklevel=2,
                )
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
        try:
            return bool(getattr(self._arguments, "is_process_zero", False))
        except Exception:
            return False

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
            old_finalizer = args.__dict__.pop("_eyvan_track_finalizer", None)
            if old_finalizer is not None:
                old_finalizer.detach()
            args.__dict__["_eyvan_track_finalizer"] = weakref.finalize(args, close_eyvan_run, run)
        else:
            super()._register_finalizer(run)

    def _detach_finalizer(self) -> None:
        args = self._arguments
        if args is not None and hasattr(args, "__dict__"):
            finalizer = args.__dict__.pop("_eyvan_track_finalizer", None)
            if finalizer is not None:
                finalizer.detach()
        super()._detach_finalizer()

    def _preflight_store_writable(self, uri: str | None, *, project: str, org: str = "default") -> None:
        _ensure_local_eyvan_store_writable(uri, project=project, org=org)

    def _log_active_banner(self, name: tp.Any, run_id: tp.Any, store_root: tp.Any) -> None:
        logger.info(
            f"Eyvan tracking active: name={name} run_id={run_id} store={store_root} (view with `eyvan dashboard`)"
        )

    def _prepare_start_kwargs(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: str | None = None,
    ) -> tuple[dict[str, tp.Any], bool, int]:
        args = self._arguments
        prefix = (getattr(args, "trainer_prefix", None) or "").strip()
        default_project = f"EasyDeL-{prefix}" if prefix else "easydel"
        project = sanitize_slug(
            getattr(args, "eyvan_track_project", None) or default_project,
            fallback="easydel",
        )
        run_name = resolve_run_name(args, trainer=trainer, model=model)
        raw_group = getattr(args, "eyvan_track_group", None)
        group = str(raw_group).strip()[:_EYVAN_MAX_NAME_LEN].strip() or None if raw_group is not None else None
        tags = auto_detect_tags(args, trainer=trainer, model=model, env_name=env_name)

        raw_uri = getattr(args, "eyvan_track_uri", None)
        uri = resolve_default_tracking_uri(
            explicit_uri=raw_uri if isinstance(raw_uri, str) else None,
            project=project,
            org="default",
        )

        flush_interval_s = float(getattr(args, "eyvan_track_flush_interval_s", 5.0))
        if not math.isfinite(flush_interval_s) or flush_interval_s <= 0:
            flush_interval_s = 5.0

        log_all_workers = bool(getattr(args, "log_all_workers", False))
        ranks = "all" if log_all_workers else "zero"
        environment = resolve_rank_environment(log_all_workers=log_all_workers)
        rank_num = effective_rank(environment)
        will_write = ranks == "all" or rank_num == 0
        try:
            run_config = trainer_logging_config(args.to_dict())
        except Exception:
            run_config = None

        start_kwargs: dict[str, tp.Any] = {
            "name": run_name,
            "project": project,
            "group": group,
            "tags": tags,
            "config": run_config,
            "uri": uri,
            "ranks": ranks,
            "episode_ranks": ranks,
            "flush_interval_s": flush_interval_s,
            "environment": environment,
        }
        raw_owner = getattr(args, "eyvan_track_owner", None)
        if isinstance(raw_owner, str) and raw_owner.strip():
            clean_owner = sanitize_utf8_text(raw_owner.strip(), _EYVAN_MAX_NAME_LEN).strip()
            if clean_owner:
                start_kwargs["owner"] = clean_owner
        raw_visibility = getattr(args, "eyvan_track_visibility", None)
        if raw_visibility is not None:
            clean_visibility = normalize_visibility(raw_visibility, field_name="eyvan_track_visibility")
            if clean_visibility is not None:
                start_kwargs["visibility"] = clean_visibility
        raw_experiment = getattr(args, "eyvan_track_experiment", None)
        if isinstance(raw_experiment, str) and raw_experiment.strip():
            clean_experiment = sanitize_utf8_text(raw_experiment.strip(), _EYVAN_MAX_NAME_LEN).strip()
            if clean_experiment:
                start_kwargs["experiment"] = clean_experiment

        return start_kwargs, will_write, rank_num

    # ---- EasyDeL context binding & TrainingArguments helpers -------------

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

        merged_extra: list[str] = list(ctx.get("extra_trainer_tags") or ())
        for raw_tag in extra_trainer_tags or ():
            slug = normalize_trainer_slug(raw_tag)
            if slug and slug not in merged_extra:
                merged_extra.append(slug)
        if merged_extra:
            ctx["extra_trainer_tags"] = tuple(merged_extra)

        if trainer is not None:
            trainer_slug = normalize_trainer_slug(type(trainer).__name__)
            if trainer_slug:
                ctx["trainer_slug"] = trainer_slug
            if bool(getattr(trainer, "lora_is_enabled", False)):
                ctx["lora_active"] = True
            peft_cfg = getattr(trainer, "peft_config", None)
            if peft_cfg is not None:
                ctx["peft_active"] = True
                if (
                    "lora" in type(peft_cfg).__name__.lower()
                    or "lora" in str(getattr(peft_cfg, "peft_type", "")).lower()
                ):
                    ctx["lora_active"] = True

        if model is not None:
            inner_model = getattr(model, "model", model)
            model_slug = extract_model_slug(None, model=inner_model, prefer_model_type=True)
            if model_slug:
                ctx["model_slug"] = model_slug
            if bool(getattr(inner_model, "lora_is_enabled", False)):
                ctx["lora_active"] = True
            qcfg = getattr(getattr(inner_model, "config", None), "quantization_config", None) or getattr(
                inner_model, "quantization_config", None
            )
            qmethod = extract_quantization_method(qcfg)
            if qmethod:
                ctx["quant_method"] = qmethod

        if env_name is not None:
            env_slug = extract_env_slug(env_name)
            if env_slug:
                ctx["env_name"] = env_slug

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
            if target is None:
                continue
            bind_fn = getattr(target, "_bind_eyvan_runtime_context", None)
            if callable(bind_fn):
                bind_fn(
                    model=model,
                    env_name=env_name,
                    extra_trainer_tags=extra_trainer_tags,
                )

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
            resolved_model_name = getattr(inner_cfg, "model_name", None) or getattr(outer_cfg, "model_name", None)
            cached = resolve_run_name(
                outer_cfg,
                model_name=resolved_model_name,
                model=model,
                trainer_slug=trainer_slug,
            )
        if hasattr(outer_cfg, "__dict__"):
            outer_cfg.__dict__["_eyvan_auto_run_name"] = cached
        if hasattr(inner_cfg, "__dict__"):
            inner_cfg.__dict__["_eyvan_auto_run_name"] = cached

    def resolve_run_name(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        trainer_slug: str | None = None,
    ) -> str:
        """Resolve and cache the human-readable Eyvan run name for this tracker."""
        return resolve_run_name(self._arguments, trainer=trainer, model=model, trainer_slug=trainer_slug)

    def log_checkpoint(
        self,
        checkpoint_path: str,
        step: int,
        *,
        is_temporary: bool = False,
    ) -> None:
        args = self._arguments
        if args is None or not getattr(args, "can_log_metrics", False):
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
        resolved_step = final_step
        resolved_ckpt = checkpoint_path
        if output is not None:
            if resolved_step is None:
                state = getattr(output, "state", None)
                if state is not None:
                    resolved_step = getattr(state, "step", None)
            if resolved_ckpt is None:
                resolved_ckpt = getattr(output, "checkpoint_path", None)
        resolved_reason = stop_reason or (type(run_exception).__name__ if run_exception is not None else None)
        super().log_final_summary(
            final_step=resolved_step,
            checkpoint_path=resolved_ckpt,
            final_eval_metrics=final_eval_metrics,
            stop_reason=resolved_reason,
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
        rewards_f32 = np.asarray(host_rewards, dtype=np.float32)
        episode_returns_np = np.where(mask_bool, rewards_f32, 0.0).sum(axis=1)
        if host_scores is not None:
            scores_f32 = np.asarray(host_scores, dtype=np.float32).reshape(-1)
            has_action_row = mask_bool.any(axis=1)
            episode_returns_np = episode_returns_np + np.where(has_action_row, scores_f32, 0.0)
        episode_lengths_np = mask_bool.sum(axis=1).astype(np.int64)
        ep_kind = "train" if is_train else "eval"
        logged = 0
        for row_idx in range(int(host_versions.shape[0])):
            ret_val = float(episode_returns_np[row_idx])
            ep_len = int(episode_lengths_np[row_idx])
            pver = int(host_versions[row_idx])
            extra_fields: dict[str, float] = {"action_tokens": float(ep_len)}
            if learner_version is not None:
                extra_fields["policy_lag"] = float(learner_version - pver)
            if host_traj_ids is not None and row_idx < host_traj_ids.shape[0]:
                extra_fields["trajectory_id"] = float(host_traj_ids[row_idx])
            if self._emit_episode(
                ret_val,
                ep_len,
                success=bool(np.isfinite(ret_val) and ret_val > 0.0),
                kind=ep_kind,
                env=env,
                policy_version=pver,
                learner_version=learner_version,
                step=learner_version,
                extra=extra_fields,
            ):
                logged += 1
        return logged

    # ---- backward-compat TrainingArguments subclass override hooks -------

    def _has_custom_args_hook(self, method_name: str) -> bool:
        args = self._arguments
        if args is None:
            return False
        cls_method = getattr(type(args), method_name, None)
        if not callable(cls_method):
            return False
        return not getattr(cls_method, "_eyvan_tracker_delegate", False)

    def _emit_episode(self, ret: tp.Any, length: int | None = None, **kwargs: tp.Any) -> bool:
        if self._has_custom_args_hook("log_eyvan_episode"):
            try:
                return bool(self._arguments.log_eyvan_episode(ret, length, **kwargs))
            except Exception as exc:
                logger.warning("Eyvan episode hook failed (%s): %s", type(exc).__name__, exc)
                return False
        return self.log_episode(ret, length, **kwargs)

    def _emit_rollout(self, steps: tp.Any = None, **kwargs: tp.Any) -> bool:
        if self._has_custom_args_hook("log_eyvan_rollout"):
            try:
                return bool(self._arguments.log_eyvan_rollout(steps, **kwargs))
            except Exception as exc:
                logger.warning("Eyvan rollout hook failed (%s): %s", type(exc).__name__, exc)
                return False
        return self.log_rollout(steps, **kwargs)

    def _emit_completions(self, prompt: str, responses: tp.Sequence[str], **kwargs: tp.Any) -> bool:
        if self._has_custom_args_hook("log_eyvan_completions"):
            try:
                return bool(self._arguments.log_eyvan_completions(prompt, responses, **kwargs))
            except Exception as exc:
                logger.warning("Eyvan completions hook failed (%s): %s", type(exc).__name__, exc)
                return False
        return self.log_completions(prompt, responses, **kwargs)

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
