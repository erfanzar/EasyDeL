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

"""Import-time compatibility and environment setup for EasyDeL."""

from __future__ import annotations

import os as _os
import pickle as _pickle
import shutil as _shutil
import sys as _sys
import types as _types
from importlib import machinery as _machinery
from importlib import util as _importlib_util
from logging import getLogger as _getlogger


def _check_bool_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag without importing JAX or ``easydel.utils``."""
    default_str = "1" if default else "0"
    return str(_os.getenv(name, default_str)).lower() in {"true", "yes", "ok", "1", "easy"}


_TPU_FLAGS_BY_GENERATION = {
    "v4": ("--xla_enable_async_all_gather=true TPU_MEGACORE=MEGACORE_DENSE "),
    "v5e": (
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true "
        "--xla_tpu_data_parallel_opt_different_sized_ops=true "
        "--xla_tpu_enable_async_collective_fusion=true "
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
        "--xla_tpu_overlap_compute_collective_tc=true "
        "--xla_enable_async_all_gather=true "
    ),
    # libtpu 0.0.48 rejects continuation fusion on v5p (viperfish).
    # Keep ordinary async collectives enabled; this restriction concerns fusion.
    "v5p": (
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=false "
        "--xla_tpu_megacore_fusion_allow_ags=false "
        "--xla_enable_async_collective_permute=true "
        "--xla_tpu_enable_ag_backward_pipelining=true "
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true "
        "--xla_tpu_data_parallel_opt_different_sized_ops=true "
        "--xla_tpu_enable_async_collective_fusion=false "
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
        "--xla_tpu_overlap_compute_collective_tc=true "
        "--xla_enable_async_all_gather=true "
    ),
    # libtpu 0.0.48 rejects continuation fusion for AllGather on v6e (ghostlite);
    # omit async collective fusion flags so libtpu keeps its platform defaults.
    "v6e": (
        "--xla_tpu_scoped_vmem_limit_kib=98304 "
        "--xla_enable_async_all_gather=true "
        "--xla_tpu_overlap_compute_collective_tc=true "
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
    ),
}

_TPU_GENERATION_ALIASES = {
    "4": "v4",
    "tpu-v4": "v4",
    "v4": "v4",
    "5e": "v5e",
    "tpu-v5e": "v5e",
    "v5e": "v5e",
    "5p": "v5p",
    "tpu-v5p": "v5p",
    "v5p": "v5p",
    "6": "v6e",
    "6e": "v6e",
    "max-6": "v6e",
    "max6": "v6e",
    "tpu-v6e": "v6e",
    "trillium": "v6e",
    "v6": "v6e",
    "v6e": "v6e",
}


def _normalize_tpu_generation(value: str | None) -> str | None:
    """Normalize a user-provided TPU generation selector."""
    if value is None:
        return None
    # GCE machine-type metadata is a resource path, not a bare type name.
    normalized = value.strip().lower().rsplit("/", 1)[-1].replace("_", "-")
    if not normalized:
        return None
    if normalized in _TPU_GENERATION_ALIASES:
        return _TPU_GENERATION_ALIASES[normalized]
    for token, generation in (
        ("v6e", "v6e"),
        ("ct6e", "v6e"),
        ("trillium", "v6e"),
        ("v5p", "v5p"),
        ("ct5p", "v5p"),
        ("v5e", "v5e"),
        ("ct5e", "v5e"),
        ("v5lite", "v5e"),
        ("ct5lp", "v5e"),
        ("v4", "v4"),
        ("ct4", "v4"),
    ):
        if normalized.startswith(token) or f"-{token}" in normalized:
            return generation
    return None


def _get_metadata_value(path: str) -> str | None:
    """Read a GCE metadata value without importing or initializing JAX."""
    try:
        import urllib.request as _urllib_request

        request = _urllib_request.Request(
            f"http://169.254.169.254/computeMetadata/v1/{path}",
            headers={"Metadata-Flavor": "Google"},
        )
        with _urllib_request.urlopen(request, timeout=0.05) as response:
            value = response.read(128).decode("utf-8", errors="ignore").strip()
    except Exception:
        return None
    return value or None


def _detect_tpu_generation_without_jax() -> str | None:
    """Infer TPU generation from environment or metadata without touching JAX."""
    for env_name in (
        "EASYDEL_TARGETED_TPU_GENERATION",
        "TPU_ACCELERATOR_TYPE",
        "TPU_TYPE",
        "TPU_VERSION",
        "ACCELERATOR_TYPE",
    ):
        generation = _normalize_tpu_generation(_os.getenv(env_name))
        if generation is not None:
            return generation

    for metadata_path in (
        "instance/attributes/accelerator-type",
        "instance/attributes/acceleratorType",
        "instance/machine-type",
    ):
        generation = _normalize_tpu_generation(_get_metadata_value(metadata_path))
        if generation is not None:
            return generation
    return None


def _maybe_apply_targeted_tpu_flags() -> str | None:
    """Apply generation-specific TPU defaults without replacing explicit flags.

    Returns:
        Normalized TPU generation string if detected, else ``None``.
    """
    explicit_generation = _os.getenv("EASYDEL_TARGETED_TPU_GENERATION")
    generation = _normalize_tpu_generation(explicit_generation)
    if explicit_generation is None or not explicit_generation.strip():
        generation = _detect_tpu_generation_without_jax()
    if generation is None:
        return None
    flags = _TPU_FLAGS_BY_GENERATION.get(generation)
    if not flags:
        return generation
    if explicit_generation is None or not explicit_generation.strip():
        _os.environ["EASYDEL_TARGETED_TPU_GENERATION"] = generation
    existing_flags = _os.getenv("LIBTPU_INIT_ARGS", "")
    # Treat generation flags as defaults, not overrides. Keep the original
    # strings intact (including quoted values), and recognize both --name=value
    # and --name value in either libtpu's or XLA's existing arguments.
    configured_names = {flag.split("=", 1)[0] for flag in (existing_flags + " " + _os.getenv("XLA_FLAGS", "")).split()}
    defaults = " ".join(flag for flag in flags.split() if flag.split("=", 1)[0] not in configured_names)
    _os.environ["LIBTPU_INIT_ARGS"] = (existing_flags + " " + defaults).strip()
    return generation


def _explicit_jax_platforms() -> tuple[str, ...]:
    """Return explicitly requested JAX platform tokens without importing JAX."""
    raw = _os.getenv("JAX_PLATFORMS") or _os.getenv("JAX_PLATFORM_NAME") or ""
    return tuple(tok.strip().lower() for tok in raw.split(",") if tok.strip())


def _is_tpu_environment_without_jax(detected_tpu_generation: str | None) -> bool:
    """Return True when the current process targets TPU without importing JAX."""
    platforms = _explicit_jax_platforms()
    if platforms:
        if "tpu" in platforms and not any(p in {"gpu", "cuda", "rocm"} for p in platforms):
            return True
        if any(p in {"gpu", "cuda", "rocm"} for p in platforms):
            return False
    if detected_tpu_generation is not None:
        return True
    return bool(_os.getenv("TPU_NAME") or _os.getenv("TPU_WORKER_ID") or _os.path.exists("/dev/accel0"))


def _is_gpu_environment_without_jax(*, is_tpu: bool) -> bool:
    """Return True when the current process targets a GPU backend without importing JAX."""
    if is_tpu:
        return False
    platforms = _explicit_jax_platforms()
    if platforms:
        return any(p in {"gpu", "cuda", "rocm"} for p in platforms)
    cuda_visible = _os.getenv("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None:
        normalized = cuda_visible.strip().lower()
        return normalized not in {"", "none", "-1", "nodevfiles"}
    for env_name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = _os.getenv(env_name)
        if val is not None and val.strip().lower() not in {"", "none", "-1"}:
            return True
    if any(_os.path.exists(path) for path in ("/dev/nvidiactl", "/dev/nvidia0", "/dev/kfd")):
        return True
    return _shutil.which("nvidia-smi") is not None


_GPU_DEFAULT_XLA_FLAGS: tuple[str, ...] = (
    "--xla_gpu_enable_pipelined_all_gather=true",
    "--xla_gpu_enable_pipelined_reduce_scatter=true",
    "--xla_gpu_enable_pipelined_all_reduce=true",
    "--xla_gpu_enable_reduce_scatter_combine_by_dim=false",
    "--xla_gpu_enable_all_gather_combine_by_dim=false",
    "--xla_gpu_all_gather_combine_threshold_bytes=268435456",
    "--xla_gpu_reduce_scatter_combine_threshold_bytes=268435456",
    "--xla_gpu_all_reduce_combine_threshold_bytes=268435456",
    "--xla_gpu_multi_streamed_windowed_einsum=true",
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_enable_cublaslt=true",
    "--xla_gpu_enable_cudnn_fmha=true",
    "--xla_gpu_force_compilation_parallelism=4",
    "--xla_gpu_enable_triton_gemm=false",
    "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,WHILE,CONDITIONAL",
)


def _ensure_optional_deepspeed_stub() -> None:
    """Provide a minimal deepspeed module for remote-code import checks."""
    try:
        if _importlib_util.find_spec("deepspeed") is not None:
            return
    except (ModuleNotFoundError, ValueError):
        return

    if "deepspeed" in _sys.modules:
        return

    _stub = _types.ModuleType("deepspeed")
    _stub.__version__ = "0.0.0"
    _stub.__spec__ = _machinery.ModuleSpec(name="deepspeed", loader=None)
    _sys.modules["deepspeed"] = _stub


def _patch_removed_jax_config_flags() -> None:
    """Ignore config flags that older dependencies may set on newer JAX."""
    try:
        import jax as _jax
    except Exception:
        return

    config = getattr(_jax, "config", None)
    update = getattr(config, "update", None)
    if update is None or getattr(update, "_easydel_removed_flag_patch", False):
        return

    removed_flags = {"jax_pmap_shmap_merge"}

    def _patched_update(name, value):
        """Swallow ``jax.config.update`` calls for removed flags.

        Args:
            name: Configuration flag name being set.
            value: New value for the flag.

        Returns:
            The original ``jax.config.update`` return value, or ``None`` when
            ``name`` is in the removed-flag denylist.
        """
        if name in removed_flags:
            return None
        return update(name, value)

    _patched_update._easydel_removed_flag_patch = True  # type: ignore[attr-defined]
    config.update = _patched_update


def _patch_transformers_import_utils() -> None:
    """Backfill removed transformers import-utils symbols for remote model code."""
    try:
        from transformers.utils import import_utils as _hf_import_utils
    except Exception:
        return

    if not hasattr(_hf_import_utils, "is_torch_fx_available"):

        def _is_torch_fx_available() -> bool:
            """Best-effort replacement for the removed HF ``is_torch_fx_available``.

            Returns:
                ``True`` when PyTorch is importable, ``False`` otherwise.
                Catches all errors and returns ``False`` defensively.
            """
            try:
                is_torch_available = getattr(_hf_import_utils, "is_torch_available", None)
                return bool(is_torch_available()) if callable(is_torch_available) else False
            except Exception:
                return False

        _hf_import_utils.is_torch_fx_available = _is_torch_fx_available


def _patch_transformers_rope_scaling_property() -> None:
    """Normalize HF ``rope_scaling`` property for legacy DeepSeek remote modules."""
    try:
        from transformers.configuration_utils import PretrainedConfig as _HFPretrainedConfig
    except Exception:
        return

    rope_scaling_prop = getattr(_HFPretrainedConfig, "rope_scaling", None)
    if not isinstance(rope_scaling_prop, property):
        return

    original_get = rope_scaling_prop.fget
    if original_get is None or getattr(original_get, "_easydel_rope_scaling_patch", False):
        return

    def _patched_get(self):
        """Return ``None`` for default-typed DeepSeek ``rope_scaling`` dicts.

        Args:
            self: Owning ``PretrainedConfig`` instance.

        Returns:
            The original property value, or ``None`` for DeepSeek v2/v3
            configs whose ``rope_scaling`` mapping uses the default rope
            type (which HF newer code interprets as "no scaling").
        """
        value = original_get(self)
        if getattr(self, "model_type", None) in {"deepseek_v2", "deepseek_v3"} and isinstance(value, dict):
            rope_type = value.get("rope_type", value.get("type"))
            if rope_type in (None, "default"):
                return None
        return value

    _patched_get._easydel_rope_scaling_patch = True  # type: ignore[attr-defined]
    _HFPretrainedConfig.rope_scaling = property(
        _patched_get,
        rope_scaling_prop.fset,
        rope_scaling_prop.fdel,
        rope_scaling_prop.__doc__,
    )


# OCD Maybe? idk why it's needed but it's here and i had to spend 1 hour to figure it out
def _patch_transformers_mrope_default_rope_validation() -> None:
    """Silence HF warnings for mRoPE metadata carried on ``rope_type='default'``."""
    try:
        from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin as _HFRotaryEmbeddingConfigMixin
    except Exception:
        return

    raw_descriptor = None
    for cls in _HFRotaryEmbeddingConfigMixin.__mro__:
        if "_check_received_keys" in cls.__dict__:
            raw_descriptor = cls.__dict__["_check_received_keys"]
            break
    if raw_descriptor is None:
        return

    if isinstance(raw_descriptor, (staticmethod, classmethod)):
        original_fn = raw_descriptor.__func__
    elif callable(raw_descriptor):
        original_fn = raw_descriptor
    else:
        return

    if getattr(original_fn, "_easydel_mrope_default_validation_patch", False):
        return

    try:
        import inspect as _inspect

        original_sig = _inspect.signature(original_fn)
    except (TypeError, ValueError):
        return

    if "rope_type" not in original_sig.parameters or "received_keys" not in original_sig.parameters:
        return
    ignore_param = original_sig.parameters.get("ignore_keys")
    has_ignore_keys = ignore_param is not None and ignore_param.kind is not _inspect.Parameter.POSITIONAL_ONLY

    mrope_metadata_keys = {"mrope_section", "mrope_interleaved"}

    def _patched_check_received_keys(*args, **kwargs):
        """Tolerate mRoPE metadata under ``rope_type='default'`` configs.

        Preserves the original descriptor type and forwards arbitrary positional
        and keyword arguments so upstream ``transformers`` signature changes do
        not break the wrapper.

        Returns:
            The original HF validator return value.
        """
        try:
            bound = original_sig.bind_partial(*args, **kwargs)
        except TypeError:
            return original_fn(*args, **kwargs)

        rope_type = bound.arguments.get("rope_type")
        received_keys = bound.arguments.get("received_keys")
        if (
            rope_type == "default"
            and isinstance(received_keys, (set, frozenset, list, tuple, dict))
            and mrope_metadata_keys.intersection(received_keys)
        ):
            if has_ignore_keys:
                existing_ignore = bound.arguments.get("ignore_keys")
                bound.arguments["ignore_keys"] = set(existing_ignore or ()) | mrope_metadata_keys
            elif isinstance(received_keys, set):
                bound.arguments["received_keys"] = received_keys - mrope_metadata_keys
            elif isinstance(received_keys, dict):
                bound.arguments["received_keys"] = {
                    k: v for k, v in received_keys.items() if k not in mrope_metadata_keys
                }
            else:
                bound.arguments["received_keys"] = type(received_keys)(
                    k for k in received_keys if k not in mrope_metadata_keys
                )
            return original_fn(*bound.args, **bound.kwargs)
        return original_fn(*args, **kwargs)

    _patched_check_received_keys._easydel_mrope_default_validation_patch = True  # type: ignore[attr-defined]
    if isinstance(raw_descriptor, staticmethod):
        _HFRotaryEmbeddingConfigMixin._check_received_keys = staticmethod(_patched_check_received_keys)
    elif isinstance(raw_descriptor, classmethod):
        _HFRotaryEmbeddingConfigMixin._check_received_keys = classmethod(_patched_check_received_keys)
    else:
        _HFRotaryEmbeddingConfigMixin._check_received_keys = _patched_check_received_keys


def _patch_transformers_init_weights_tie_signature() -> None:
    """Handle legacy remote-model ``tie_weights()`` signature changes."""
    try:
        from transformers.modeling_utils import PreTrainedModel as _HFPreTrainedModel
    except Exception:
        return

    original_init_weights = getattr(_HFPreTrainedModel, "init_weights", None)
    if original_init_weights is None or getattr(original_init_weights, "_easydel_tie_patch", False):
        return

    def _patched_init_weights(self):
        """Retry weight tying when HF's new ``init_weights`` signature is stale.

        Args:
            self: The HuggingFace ``PreTrainedModel`` instance.

        Returns:
            The original ``init_weights`` return value, or the result of
            ``self.tie_weights()`` when the call fails because the remote
            model uses the legacy signature.
        """
        try:
            return original_init_weights(self)
        except TypeError as exc:
            if "recompute_mapping" not in str(exc):
                raise
            return self.tie_weights()

    _patched_init_weights._easydel_tie_patch = True  # type: ignore[attr-defined]
    _HFPreTrainedModel.init_weights = _patched_init_weights


def _patch_eformer_exception_serialization() -> None:
    """Replace non-picklable remote exceptions with a safe fallback."""
    try:
        from eray import ExceptionInfo as _ExceptionInfo
    except Exception:
        return

    original_ser_exc_info = _ExceptionInfo.ser_exc_info.__func__
    if getattr(original_ser_exc_info, "_easydel_picklable_exc_patch", False):
        return

    def _coerce_picklable_exception(exception: BaseException | None) -> BaseException | None:
        """Return ``exception`` if picklable, else a ``RuntimeError`` fallback.

        Args:
            exception: Exception to make safe for ``pickle.dumps``.

        Returns:
            ``None`` when ``exception`` is ``None``; the original exception
            when it round-trips through ``pickle``; otherwise a
            ``RuntimeError`` that preserves the qualified type name,
            ``str(exception)``, and any attached ``__notes__``.
        """
        if exception is None:
            return None
        try:
            _pickle.loads(_pickle.dumps(exception))
            return exception
        except Exception:
            exc_type = f"{exception.__class__.__module__}.{exception.__class__.__qualname__}"
            try:
                message = str(exception)
            except Exception:
                message = repr(exception)
            fallback = RuntimeError(f"{exc_type}: {message}")
            notes = getattr(exception, "__notes__", None)
            if notes:
                for note in notes:
                    try:
                        fallback.add_note(note)
                    except Exception:
                        break
            return fallback

    def _patched_ser_exc_info(cls, exception: BaseException | None = None):
        """Sanitize the inner exception of an ``ExceptionInfo`` for pickling.

        Args:
            cls: The ``ExceptionInfo`` class (classmethod plumbing).
            exception: Exception to capture; ``None`` defers to the original
                implementation's default behavior.

        Returns:
            The original ``ExceptionInfo`` with ``ex`` replaced by a
            pickle-safe value.
        """
        exc_info = original_ser_exc_info(cls, exception)
        exc_info.ex = _coerce_picklable_exception(exc_info.ex)
        return exc_info

    _patched_ser_exc_info._easydel_picklable_exc_patch = True  # type: ignore[attr-defined]
    _ExceptionInfo.ser_exc_info = classmethod(_patched_ser_exc_info)


def _apply_auto_environment() -> bool:
    """Apply EasyDeL's default environment and logging setup.

    Returns:
        ``True`` if this call set ``JAX_TRACEBACK_FILTERING="off"`` because it
        was previously unset (signaling that live JAX config should be synced
        once JAX is imported), else ``False``.
    """
    if not _check_bool_flag("EASYDEL_AUTO", True):
        return False

    _sys.setrecursionlimit(10000)

    _getlogger("jax._src.xla_bridge").setLevel(30)
    _getlogger("jax._src.mesh_utils").setLevel(30)
    _getlogger("jax._src.distributed").setLevel(30)

    _getlogger("httpx").setLevel(30)
    _getlogger("httpx2").setLevel(30)
    _getlogger("httpcore").setLevel(30)
    _getlogger("httpcore2").setLevel(30)
    _getlogger("datasets").setLevel(30)

    _getlogger("numexpr.utils").setLevel(30)
    _getlogger("numexpr").setLevel(30)

    _getlogger("eray-executor").setLevel(30)
    _getlogger("absl").setLevel(30)

    _os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

    _os.environ.setdefault("KMP_AFFINITY", "noverbose")
    _os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
    _os.environ.setdefault("GLOG_minloglevel", "3")
    _os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    _os.environ.setdefault("TPU_MIN_LOG_LEVEL", "4")
    _os.environ.setdefault("TPU_STDERR_LOG_LEVEL", "4")

    _os.environ.setdefault("TPU_LOG_DIR", "disabled")
    _os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    detected_tpu = _maybe_apply_targeted_tpu_flags()
    is_tpu = _is_tpu_environment_without_jax(detected_tpu)
    is_gpu = _is_gpu_environment_without_jax(is_tpu=is_tpu)

    if not is_tpu:
        existing_xla_flags = _os.getenv("XLA_FLAGS", "")
        configured_names = {flag.split("=", 1)[0] for flag in existing_xla_flags.split()}
        candidate_flags = list(_GPU_DEFAULT_XLA_FLAGS)
        if is_gpu:
            candidate_flags.append("--xla_disable_hlo_passes=collective-permute-motion")
        defaults = " ".join(flag for flag in candidate_flags if flag.split("=", 1)[0] not in configured_names)
        if defaults:
            _os.environ["XLA_FLAGS"] = f"{existing_xla_flags} {defaults}".strip()

    if is_gpu:
        _os.environ.setdefault("CACHE_TRITON_KERNELS", "1")
        _os.environ.setdefault("NCCL_LL128_BUFFSIZE", "-2")
        _os.environ.setdefault("NCCL_LL_BUFFSIZE", "-2")
        _os.environ.setdefault("NCCL_PROTO", "SIMPLE,LL,LL128")

    if _os.getenv("XLA_PYTHON_CLIENT_MEM_FRACTION", None) is None:
        _os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "1.0"
    set_traceback_filtering = False
    if _os.getenv("JAX_TRACEBACK_FILTERING", None) is None:
        _os.environ["JAX_TRACEBACK_FILTERING"] = "off"
        set_traceback_filtering = True
    return set_traceback_filtering


def _sync_live_jax_traceback_filtering() -> None:
    """Mirror ``JAX_TRACEBACK_FILTERING=off`` into live JAX config after JAX loads."""
    if _os.getenv("JAX_TRACEBACK_FILTERING", None) == "off":
        import jax as _jax

        _jax.config.update("jax_traceback_filtering", "off")


def _validate_dependency_versions() -> None:
    """Enforce sibling compatibility using EasyDeL's installed requirements.

    Release tooling updates the package metadata, so it is the single source
    of truth for the supported eformer and ejkernel versions.

    Raises:
        ImportError: If an installed sibling does not satisfy its requirement.
    """
    from importlib.metadata import requires, version

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    for requirement_text in requires("easydel") or ():
        requirement = Requirement(requirement_text)
        name = canonicalize_name(requirement.name)
        if name not in {"eformer", "ejkernel"}:
            continue
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        installed_version = version(requirement.name)
        if not requirement.specifier.contains(installed_version, prereleases=True):
            raise ImportError(
                f"This version of EasyDeL requires {requirement.name}{requirement.specifier}, "
                f"but found {requirement.name} {installed_version}."
            )


def apply_linkup() -> None:
    """Run EasyDeL import-time compatibility patches and environment setup.

    Applies environment variables (``XLA_FLAGS``, ``LIBTPU_INIT_ARGS``,
    ``NCCL_*``, ``XLA_PYTHON_CLIENT_MEM_FRACTION``) **first**, before any
    downstream patch or submodule imports ``jax`` / ``jaxlib``, so XLA reads
    EasyDeL's GPU command-buffer and collective-pipelining flags on startup.
    """
    should_sync_traceback_filtering = _apply_auto_environment()
    _ensure_optional_deepspeed_stub()
    _patch_transformers_rope_scaling_property()
    _patch_transformers_mrope_default_rope_validation()
    _patch_transformers_import_utils()
    _patch_eformer_exception_serialization()
    _patch_transformers_init_weights_tie_signature()
    _patch_removed_jax_config_flags()
    if should_sync_traceback_filtering:
        _sync_live_jax_traceback_filtering()


def _is_ray_driver() -> bool:
    """Whether this process is a connected Ray driver (``ray.init()`` ran before ``import easydel``)."""
    import sys as _sys

    ray = _sys.modules.get("ray")
    if ray is None:
        return False
    try:
        if not ray.is_initialized():
            return False
        from ray._private import worker as _worker

        return _worker.global_worker.mode == _worker.SCRIPT_MODE
    except Exception:
        return False


def _ray_driver_dispatches_to_other_tpu_hosts() -> bool:
    """Whether the connected Ray cluster has live TPU nodes other than this driver's own node."""
    try:
        import ray

        me = ray.get_runtime_context().get_node_id()
        return any(
            n.get("Alive") and float((n.get("Resources") or {}).get("TPU", 0) or 0) > 0 and n.get("NodeID") != me
            for n in ray.nodes()
        )
    except Exception:
        return False


def initialize_distributed(logger) -> bool:
    """Initialize distributed JAX when enabled.

    Returns:
        Whether distributed initialization was enabled.
    """
    _os.environ.setdefault("JAX_ENABLE_PREEMPTION_SERVICE", "true")
    distributed_init_enabled = _check_bool_flag("ENABLE_DISTRIBUTED_INIT", True)
    if _is_ray_driver():
        if distributed_init_enabled:
            # A Ray driver dispatches work to the slice's hosts; joining the slice world here would block until every
            # host joined it too. Engines built from the driver run in Ray tasks that join their own worlds.
            logger.debug("Ray driver: not joining the JAX distributed world at import.")
            distributed_init_enabled = False
        if _ray_driver_dispatches_to_other_tpu_hosts():
            # Outside the slice world this process cannot drive the slice's TPU, and taking this host's chips would
            # starve the task scheduled here. A local single-host Ray cluster keeps its TPU.
            import jax as _jax
            from jax._src import xla_bridge as _xb

            if not _xb._backends:
                _jax.config.update("jax_platforms", "cpu")
                logger.debug("Ray driver over other TPU hosts: JAX stays on CPU in this process.")
    if distributed_init_enabled:
        import jax as _jax

        _jax.config.update("jax_enable_preemption_service", True)
        if _jax.distributed.is_initialized():
            logger.debug("JAX distributed already initialized; using existing setup.")
        else:
            from eformer.executor import DistributedConfig as _DistributedConfig

            try:
                _DistributedConfig().initialize()
            except RuntimeError:
                if _jax.distributed.is_initialized():
                    logger.debug("JAX distributed already initialized; using existing setup.")
                else:
                    raise
    else:
        distributed_msg = (
            "Skipping initialization of `DistributedConfig` (ENABLE_DISTRIBUTED_INIT=0), "
            "you can initialize that via `ed.init_cluster()`."
        )
        if "ENABLE_DISTRIBUTED_INIT" in _os.environ:
            logger.info(distributed_msg)
        else:
            logger.debug(distributed_msg)
    return distributed_init_enabled
