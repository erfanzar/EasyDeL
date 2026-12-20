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

"""Configuration normalization, coercion, validation, and atomic I/O for ELM."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import typing as tp
from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from typing import Any, cast

import jax
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike, is_remote_path
from jax import numpy as jnp

from easydel.infra.base_config import _REMOVED_BASE_CONFIG_KEYS, EasyDeLBaseConfigDict
from easydel.infra.factory import TASK_ALIASES as TASK_ALIASES
from easydel.infra.factory import TaskType
from easydel.infra.factory import normalize_task as normalize_task
from easydel.layers.quantization._quants import QuantizationConfig  # pyright: ignore[reportPrivateLocalImportUsage]

from .defaults import DEFAULTS
from .types import DTypeLike, PrecisionLike, eLMConfig  # pyright: ignore[reportPrivateLocalImportUsage]

logger = get_logger(__name__)

_DTYPE_ABBREV: dict[str, jnp.dtype] = {
    "nvfp8": jnp.float8_e4m3,
    "mxfp8": jnp.float8_e5m2,
    "mxfp4": jnp.float4_e2m1fn,
    "fp8": jnp.float8_e5m2,
    "float8": jnp.float8_e5m2,
    "fp8_e4m3": jnp.float8_e4m3,
    "float8_e4m3": jnp.float8_e4m3,
    "fp8_e4m3fn": jnp.float8_e4m3fn,
    "float8_e4m3fn": jnp.float8_e4m3fn,
    "fp8_e4m3fnuz": jnp.float8_e4m3fnuz,
    "float8_e4m3fnuz": jnp.float8_e4m3fnuz,
    "fp8_e4m3b11fnuz": jnp.float8_e4m3b11fnuz,
    "float8_e4m3b11fnuz": jnp.float8_e4m3b11fnuz,
    "fp8_e3m4": jnp.float8_e3m4,
    "float8_e3m4": jnp.float8_e3m4,
    "fp8_e8m0fnu": jnp.float8_e8m0fnu,
    "float8_e8m0fnu": jnp.float8_e8m0fnu,
    "bf16": jnp.bfloat16,
    "bfloat16": jnp.bfloat16,
    "fp16": jnp.float16,
    "float16": jnp.float16,
    "f16": jnp.float16,
    "fp32": jnp.float32,
    "float32": jnp.float32,
    "f32": jnp.float32,
    "fp64": jnp.float64,
    "float64": jnp.float64,
    "f64": jnp.float64,
}

_BASE_DTYPE_FIELDS: frozenset[str] = frozenset(
    {"attn_dtype", "kvdtype", "attn_softmax_dtype", "mla_attn_dtype", "mla_attn_softmax_dtype"}
)


def prune_nones(obj: Any) -> Any:
    """Recursively drop ``None`` values from dicts (preserving sequence entries)."""
    if isinstance(obj, dict):
        return {k: prune_nones(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return type(obj)(prune_nones(v) for v in obj)
    return obj


def as_map(cfg: Any) -> dict[str, Any]:
    """Convert a dataclass instance (pruning ``None``s) or ``Mapping`` into a plain ``dict``.

    Raises:
        TypeError: If *cfg* is neither a dataclass nor a ``Mapping``.
    """
    if is_dataclass(cfg):
        return cast(dict[str, Any], prune_nones(asdict(cfg)))
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError(f"Unsupported config type: {type(cfg)!r}")


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *overlay* on top of *base* without mutating either dict."""
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def clone_config(obj: Any) -> Any:
    """Recursively copy config containers and dataclass values while keeping runtime handles shared."""
    if isinstance(obj, dict):
        return {k: clone_config(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_config(v) for v in obj]
    if type(obj) is tuple:
        return tuple(clone_config(v) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        cloned = copy(obj)
        for field_obj in fields(obj):
            object.__setattr__(cloned, field_obj.name, clone_config(getattr(obj, field_obj.name)))
        return cloned
    return obj


def coerce_dtype(x: DTypeLike | None) -> jnp.dtype:
    """Convert a dtype string, JAX dtype, or ``None`` into a JAX ``jnp.dtype`` (fallback ``float32``)."""
    if x is None:
        return jnp.float32
    if isinstance(x, str):
        abbrev = _DTYPE_ABBREV.get(x.lower())
        if abbrev is not None:
            return abbrev
    try:
        return jnp.dtype(x)
    except Exception:
        return jnp.float32


def coerce_precision(p: PrecisionLike) -> jax.lax.Precision | None:
    """Convert a precision name, integer, or enum into ``jax.lax.Precision`` (fallback ``DEFAULT``)."""
    if p is None:
        return None
    if isinstance(p, jax.lax.Precision):
        return p
    try:
        if isinstance(p, int) and not isinstance(p, bool):
            return jax.lax.Precision(p)
        return jax.lax.Precision(str(p).strip().lower())
    except ValueError:
        return jax.lax.Precision.DEFAULT


def coerce_partition_axis(value: tp.Any) -> tp.Any:
    """Convert a ``PartitionAxis``, mapping (YAML/dict form), or ``None`` into ``PartitionAxis | None``."""
    if value is None:
        return None
    from spectrax import PartitionAxis

    if isinstance(value, PartitionAxis):
        return value
    if isinstance(value, tp.Mapping):
        return PartitionAxis(**{k: tuple(v) if isinstance(v, list) else v for k, v in value.items()})
    return value


class _CodeEvalMetricProxy:
    """Proxy wrapping HF ``code_eval`` to inject worker/timeout overrides in a subprocess."""

    def __init__(self, metric: Any, *, num_workers: int | None = None, timeout: float | None = None):
        self._metric = metric
        self._num_workers = None if num_workers is None else int(num_workers)
        self._timeout = None if timeout is None else float(timeout)

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        if self._num_workers is not None:
            kwargs["num_workers"] = self._num_workers
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        return _run_code_eval_metric_compute(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._metric, name)


_CODE_EVAL_METRIC_RUNNER = r"""
import base64
import os
import pickle
import sys

import evaluate


def main():
    payload = pickle.loads(base64.b64decode(sys.stdin.buffer.read()))
    metric = evaluate.load("code_eval")
    kwargs = {}
    if payload["num_workers"] is not None:
        kwargs["num_workers"] = payload["num_workers"]
    if payload["timeout"] is not None:
        kwargs["timeout"] = payload["timeout"]
    result = metric.compute(
        references=payload["references"],
        predictions=payload["predictions"],
        k=payload["k"],
        **kwargs,
    )
    sys.stdout.buffer.write(base64.b64encode(pickle.dumps(result)))


if __name__ == "__main__":
    main()
"""


def _estimate_code_eval_timeout(
    *,
    predictions: list[list[str]],
    num_workers: int | None,
    timeout: float | None,
) -> float:
    """Compute a conservative outer wall-clock timeout (seconds, min 60s) for ``code_eval``."""
    if not predictions:
        return 60.0
    sample_timeout = 3.0 if timeout is None else float(timeout)
    worker_count = max(1, 4 if num_workers is None else int(num_workers))
    n_candidates = sum(len(candidate_group) for candidate_group in predictions)
    return max(60.0, ((n_candidates * sample_timeout) / worker_count) * 5.0 + 60.0)


def _run_code_eval_metric_compute(*args: Any, **kwargs: Any) -> Any:
    """Execute HF ``code_eval.compute`` in an isolated CPU-only Python subprocess."""
    if args:
        raise TypeError("code_eval.compute is expected to be called with keyword arguments only")
    payload = {
        "references": kwargs["references"],
        "predictions": kwargs["predictions"],
        "k": kwargs.get("k", [1, 10, 100]),
        "num_workers": kwargs.get("num_workers"),
        "timeout": kwargs.get("timeout"),
    }
    encoded_payload = base64.b64encode(pickle.dumps(payload))
    env = dict(os.environ)
    env.setdefault("HF_ALLOW_CODE_EVAL", "1")
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("ENABLE_DISTRIBUTED_INIT", "0")
    completed = subprocess.run(
        [sys.executable, "-c", _CODE_EVAL_METRIC_RUNNER],
        input=encoded_payload,
        capture_output=True,
        timeout=_estimate_code_eval_timeout(
            predictions=payload["predictions"],
            num_workers=payload["num_workers"],
            timeout=payload["timeout"],
        ),
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError("Standalone code_eval compute failed" + (f": {stderr.splitlines()[-1]}" if stderr else "."))
    return pickle.loads(base64.b64decode(completed.stdout))


def _patch_loaded_code_eval_metric(
    metric: Any,
    *,
    num_workers: int | None,
    timeout: float | None,
) -> Any:
    """Wrap a loaded HF ``code_eval`` metric with isolated subprocess execution."""
    return _CodeEvalMetricProxy(metric, num_workers=num_workers, timeout=timeout)


@contextlib.contextmanager
def override_lm_eval_code_exec(
    *,
    num_workers: int | None = None,
    timeout: float | None = None,
):
    """Context manager patching lm-eval's ``code_eval`` scorer to run out-of-process with overrides.

    Args:
        num_workers: Optional worker-count override.
        timeout: Optional per-sample execution timeout in seconds.
    """
    if num_workers is None and timeout is None:
        yield
        return

    patched: list[tuple[Any, str, Any]] = []
    try:
        import evaluate as hf_evaluate  # pyright: ignore[reportMissingImports]
    except Exception:
        hf_evaluate = None

    if hf_evaluate is not None:
        original_load = getattr(hf_evaluate, "load", None)
        if callable(original_load):

            def _patched_load(path: Any, *args: Any, **kwargs: Any) -> Any:
                metric = original_load(path, *args, **kwargs)
                if isinstance(path, str) and path == "code_eval":
                    return _patch_loaded_code_eval_metric(metric, num_workers=num_workers, timeout=timeout)
                return metric

            hf_evaluate.load = _patched_load
            patched.append((hf_evaluate, "load", original_load))

    for module_name, attr_name in (
        ("lm_eval.tasks.humaneval.utils", "compute_"),
        ("lm_eval.tasks.mbpp.utils", "pass_at_k"),
    ):
        module = sys.modules.get(module_name)
        original = getattr(module, attr_name, None) if module is not None else None
        if original is not None:
            setattr(
                module, attr_name, _patch_loaded_code_eval_metric(original, num_workers=num_workers, timeout=timeout)
            )
            patched.append((module, attr_name, original))

    try:
        yield
    finally:
        for module, attr_name, original in reversed(patched):
            setattr(module, attr_name, original)


def _stringify_callable(obj: Any) -> str:
    """Return a deterministic ``module.qualname`` identifier for a callable."""
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if module and qualname:
        return f"{module}.{qualname}"
    return qualname or repr(obj)


def make_serializable(obj: Any) -> Any:
    """Recursively convert config objects into JSON/YAML-safe primitives.

    Raises:
        TypeError: If *obj* cannot be converted by any supported rule.
    """
    if isinstance(obj, Enum):
        return make_serializable(obj.value)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset, jax.sharding.PartitionSpec)):
        return [make_serializable(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return make_serializable(asdict(obj))
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return make_serializable(obj.model_dump())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return make_serializable(obj.to_dict())
    if isinstance(obj, os.PathLike) or hasattr(obj, "__fspath__"):
        return os.fspath(obj)
    if callable(obj):
        return _stringify_callable(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return make_serializable(obj.tolist())
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"Object of type {type(obj).__name__} is not serializable")


def write_text_atomic(path: str | os.PathLike | ePathLike, data: str, *, encoding: str = "utf-8") -> None:
    """Atomically write *data* to a local (temp-file + ``os.replace``) or remote (``ePath.write_bytes``) path."""
    target = ePath(path)
    if is_remote_path(target):
        target.write_bytes(data.encode(encoding))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(data)
        os.replace(tmp_path, str(target))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def resolve_task(cfg: eLMConfig) -> TaskType:
    """Resolve the :class:`TaskType` from *cfg*, inferring from HF config when ``None``/``AUTO_BIND``."""
    task = normalize_task(cfg["model"].get("task"))
    if task is None or task == TaskType.AUTO_BIND:
        model_name = cfg["model"].get("name_or_path")
        if model_name:
            from easydel.modules.auto.auto_configuration import infer_task_from_hf_config

            inferred = infer_task_from_hf_config(model_name)
            if inferred is not None:
                return inferred
        return TaskType.CAUSAL_LM
    return task


def normalize(cfg: eLMConfig | Mapping[str, Any]) -> eLMConfig:
    """Merge *cfg* with ``DEFAULTS``, normalize quantization shorthands, and infer ``max_model_len``.

    Raises:
        ValueError: If ``model.name_or_path`` is missing.
    """
    raw = as_map(cfg)
    if "model" not in raw or "name_or_path" not in raw["model"]:
        raise ValueError("Config must include model.name_or_path")
    merged = deep_merge(clone_config(DEFAULTS), clone_config(raw))

    quant = merged.get("quantization", {})
    raw_quant = raw.get("quantization", {})
    method = quant.get("method")
    if method is not None or quant.get("model") is not None:
        quant_model = quant.get("model")
        quant_values = quant_model.to_dict() if isinstance(quant_model, QuantizationConfig) else dict(quant_model or {})
        if method is not None:
            quant_values.setdefault("dtype", "int8" if method == "a8bit" else method)
            if "apply_quantization" not in raw_quant:
                quant["apply_quantization"] = True
        if quant.get("linear_pattern") is not None:
            quant_values["pattern"] = quant["linear_pattern"]
        if quant.get("linear_group_size") is not None:
            quant_values["group_size"] = quant["linear_group_size"]
        elif "group_size" not in quant_values and (method is not None or "group_size" in raw_quant):
            quant_values["group_size"] = quant["group_size"]
        quant["model"] = QuantizationConfig(**quant_values)

    vals = dict(merged.get("base_config", {}).get("values", {}) or {})
    esurge_cfg = merged.setdefault("esurge", {})
    runtime_cfg = esurge_cfg.setdefault("runtime", {})
    if runtime_cfg.get("max_model_len") is None and esurge_cfg.get("max_model_len") is None:
        mlen = vals.get("mask_max_position_embeddings") or vals.get("freq_max_position_embeddings")
        if mlen is not None:
            runtime_cfg["max_model_len"] = int(mlen)

    return cast(eLMConfig, cast(object, merged))


def materialize_base_config(cfg: eLMConfig, prefer: tp.Literal["base", "sections"] = "base") -> EasyDeLBaseConfigDict:
    """Consolidate ELM sections into an ``EasyDeLBaseConfigDict`` for model initialization.

    Args:
        cfg: Raw or normalized ELM configuration.
        prefer: Conflict resolution preference - ``"base"`` keeps ``base_config.values``;
            ``"sections"`` lets loader/sharding/quantization sections override.
    """
    cfg = normalize(cfg)
    raw_base = {
        k: v
        for k, v in dict(cfg.get("base_config", {}).get("values", {}) or {}).items()
        if k not in _REMOVED_BASE_CONFIG_KEYS
    }
    base = {k: coerce_dtype(v) if k in _BASE_DTYPE_FIELDS and v is not None else v for k, v in raw_base.items()}

    loader = cfg.get("loader", {})
    sharding = cfg.get("sharding", {})
    platform = cfg.get("platform", {})
    quant = cfg.get("quantization", {})
    esurge = cfg.get("esurge", {})

    def set_maybe(k: str, v: Any) -> None:
        if v is None:
            return
        if prefer == "sections":
            base[k] = v
        else:
            base.setdefault(k, v)

    # attn_softmax_dtype is deliberately NOT derived from loader.dtype so softmax stays float32.
    set_maybe("attn_dtype", coerce_dtype(loader.get("dtype")))
    esurge_model = esurge.get("model", {})
    kv_cache_dtype = esurge_model.get("kv_cache_dtype", esurge.get("kv_cache_dtype"))
    set_maybe("kvdtype", coerce_dtype(kv_cache_dtype if kv_cache_dtype is not None else loader.get("dtype")))

    set_maybe("partition_axis", sharding.get("partition_axis"))
    set_maybe("backend", platform.get("backend"))
    set_maybe("platform", platform.get("platform"))
    set_maybe("use_ring_of_experts", sharding.get("use_ring_of_experts"))
    set_maybe("fsdp_is_ep_bound", sharding.get("fsdp_is_ep_bound"))
    set_maybe("sp_is_ep_bound", sharding.get("sp_is_ep_bound"))

    kv_quant = quant.get("kv_cache")
    if kv_quant is not None and not isinstance(kv_quant, QuantizationConfig):
        kv_quant = QuantizationConfig(**kv_quant)
    set_maybe("kv_cache_quantization_config", kv_quant)

    set_maybe("quantization_config", quant.get("model"))
    set_maybe("use_qmm_best_config", quant.get("use_qmm_best_config"))
    set_maybe("qmm_platform_override", quant.get("qmm_platform_override"))
    set_maybe("qmm_tpu_path_override", quant.get("qmm_tpu_path_override"))

    runtime = esurge.get("runtime", {}) if isinstance(esurge.get("runtime"), Mapping) else {}
    max_model_len = runtime.get("max_model_len", esurge.get("max_model_len"))
    if max_model_len is not None:
        mlen = int(max_model_len)
        set_maybe("mask_max_position_embeddings", mlen)
        set_maybe("freq_max_position_embeddings", mlen)

    set_maybe("operation_configs", cfg.get("base_config", {}).get("operation_configs"))

    trainer_cfg = cfg.get("trainer", {})
    mpmd_scheduler = trainer_cfg.get("mpmd_scheduler") if isinstance(trainer_cfg, Mapping) else None
    if mpmd_scheduler is not None:
        vsr = getattr(mpmd_scheduler, "virtual_stages_per_rank", None)
        if callable(vsr):
            try:
                set_maybe("pipeline_virtual_stages", max(1, int(vsr())))
            except Exception:
                pass
        stage_layout = getattr(mpmd_scheduler, "stage_layout", None)
        if isinstance(stage_layout, str) and stage_layout:
            set_maybe("pipeline_stage_layout", stage_layout)

    return cast(EasyDeLBaseConfigDict, cast(object, base))


def validate(cfg_like: eLMConfig | Mapping[str, Any]) -> None:
    """Validate normalized ELM configuration consistency.

    Raises:
        ValueError: If sharding ``axis_dims`` / ``axis_names`` lengths mismatch or dims are invalid.
    """
    cfg = normalize(cfg_like)
    sh = cfg.get("sharding", {})
    dims = sh.get("axis_dims", ())
    names = sh.get("axis_names", ())
    if len(dims) != len(names):
        raise ValueError(f"sharding.axis_dims ({len(dims)}) must match sharding.axis_names ({len(names)})")
    if any((d == 0 or d < -1) for d in dims):
        raise ValueError("sharding.axis_dims must be positive or -1 (auto)")


def save_elm_config(
    config: eLMConfig | Mapping[str, Any],
    json_file_path: str | os.PathLike | ePathLike,
) -> None:
    """Normalize, serialize, and atomically write an ELM config to *json_file_path*."""
    cfg = make_serializable(normalize(config))
    write_text_atomic(json_file_path, json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_elm_config(json_file_path: str | os.PathLike | ePathLike) -> eLMConfig:
    """Read, validate, and normalize an ELM config from a JSON file.

    Raises:
        FileNotFoundError: If *json_file_path* does not exist.
        ValueError: If the file contains invalid JSON.
        TypeError: If the JSON root is not an object.
    """
    json_path = ePath(json_file_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Config file not found: {json_file_path}")
    try:
        raw_config = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in config file {json_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc
    if not isinstance(raw_config, Mapping):
        raise TypeError(f"Config file must contain a JSON object, got {type(raw_config).__name__}.")
    return normalize(raw_config)
