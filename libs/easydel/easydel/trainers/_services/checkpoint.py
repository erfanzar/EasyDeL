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
"""Checkpoint serialization, retention, resume discovery, and preemption services for :class:`BaseTrainer`."""

from __future__ import annotations

import json
import os
import typing as tp
from datetime import datetime

import jax
import numpy as np
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from jax import numpy as jnp

from easydel.infra.base_state import EasyDeLState
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLPreemptionSignal, EasyDeLTimerError
from easydel.utils import is_remote_path

from ..trainer_protocol import TrainerOutput
from . import bt_attr

_logger = get_logger(__name__)

DEFAULT_ARGS_JSON_NAME = "easydel-training-arguments.json"


def _log():
    return bt_attr("logger", _logger)


def _epath(path):
    return bt_attr("ePath", ePath)(path)


def _is_remote(path) -> bool:
    return bool(bt_attr("is_remote_path", is_remote_path)(path))


def _debug(msg: str) -> None:
    bt_attr("log_debug_maybe", _log().debug)(msg)


def _place_array_on_sharding(value: jax.Array, sharding: jax.sharding.Sharding) -> jax.Array:
    """Place a scalar or host-replicated array onto ``sharding``, safely supporting multi-host shardings."""
    host = np.asarray(jax.device_get(value))
    if not getattr(sharding, "is_fully_addressable", True):
        return jax.make_array_from_callback(host.shape, sharding, lambda idx, h=host: h[idx])
    return jax.device_put(host, sharding)


def apply_step_start_point(trainer: tp.Any) -> None:
    """Initialize a fresh training state from ``step_start_point`` when requested."""
    requested_step_value = trainer.arguments.step_start_point
    if trainer.model_state is None or requested_step_value is None:
        return

    log = _log()
    requested_step = int(requested_step_value)
    force_step_start_point = trainer.arguments.force_step_start_point
    current_step = int(jax.device_get(trainer.model_state.step))
    step_dtype = getattr(trainer.model_state.step, "dtype", jnp.int32)
    normalized_step = jnp.asarray(requested_step, dtype=step_dtype)
    if isinstance(trainer.model_state.step, jax.Array):
        step_sharding = getattr(trainer.model_state.step, "sharding", None)
        if isinstance(step_sharding, jax.sharding.Sharding):
            normalized_step = _place_array_on_sharding(normalized_step, step_sharding)
    if current_step == requested_step:
        if not isinstance(trainer.model_state.step, jax.Array):
            trainer.model_state = trainer.model_state.replace(step=normalized_step)
        return
    if current_step != 0 and not trainer._resumed_from_checkpoint and not force_step_start_point:
        log.warning(
            f"Ignoring step_start_point={requested_step} because model_state.step is already "
            f"{current_step}. Use a fresh state, checkpoint resume, or set "
            "`force_step_start_point=True` to override it."
        )
        return

    trainer.model_state = trainer.model_state.replace(step=normalized_step)
    if trainer._resumed_from_checkpoint:
        log.info(f"Overrode resumed checkpoint step from {current_step} to {requested_step} via step_start_point.")
    elif force_step_start_point and current_step != 0:
        log.info(
            f"Force-overrode loaded state step from {current_step} to {requested_step} via `force_step_start_point`."
        )
    else:
        log.info(f"Initialized model_state.step to {requested_step} from step_start_point.")


def apply_step_start_point_to_optimizer_state(trainer: tp.Any) -> None:
    """Align optimizer and scheduler counters with ``step_start_point``."""
    requested_step_value = getattr(trainer.arguments, "step_start_point", None)
    if (
        trainer.model_state is None
        or requested_step_value is None
        or getattr(trainer.model_state, "opt_state", None) is None
    ):
        return

    requested_step = int(requested_step_value)
    if int(jax.device_get(trainer.model_state.step)) != requested_step:
        return

    updated = {"changed": False}

    def _count_value_like(leaf):
        leaf_dtype = getattr(leaf, "dtype", getattr(trainer.model_state.step, "dtype", jnp.int32))
        value = jnp.asarray(requested_step, dtype=leaf_dtype)
        leaf_shape = tuple(getattr(leaf, "shape", ()))
        if leaf_shape != ():
            value = jnp.full(leaf_shape, requested_step, dtype=leaf_dtype)
        if isinstance(leaf, jax.Array):
            leaf_sharding = getattr(leaf, "sharding", None)
            if isinstance(leaf_sharding, jax.sharding.Sharding):
                value = _place_array_on_sharding(value, leaf_sharding)
        return value

    def _has_named_count(node) -> bool:
        return hasattr(node, "_replace") and "count" in getattr(node, "_fields", ())

    def _has_replaceable_count(node) -> bool:
        if node is None:
            return False
        if _has_named_count(node):
            return True
        inner_state = getattr(node, "inner_state", None)
        return inner_state is not None and _has_named_count(inner_state)

    def _seed_count_object(node):
        if not _has_replaceable_count(node):
            return node
        replacements = {}
        if _has_named_count(node):
            replacements["count"] = _count_value_like(node.count)
        inner_state = getattr(node, "inner_state", None)
        if inner_state is not None and _has_named_count(inner_state):
            replacements["inner_state"] = inner_state._replace(count=_count_value_like(inner_state.count))
        if not replacements:
            return node
        updated["changed"] = True
        return node._replace(**replacements)

    def _seed_count(path, leaf):
        if not path:
            return leaf
        key = path[-1]
        key_name = getattr(key, "name", None)
        key_name = key_name if key_name is not None else getattr(key, "key", None)
        if key_name != "count":
            return leaf
        updated["changed"] = True
        return _count_value_like(leaf)

    opt_state = jax.tree_util.tree_map(_seed_count_object, trainer.model_state.opt_state, is_leaf=_has_replaceable_count)
    opt_state = jax.tree_util.tree_map_with_path(_seed_count, opt_state)
    if updated["changed"]:
        trainer.model_state = trainer.model_state.replace(opt_state=opt_state)
        _log().info(f"Aligned optimizer/scheduler counters to step_start_point={requested_step}.")


def save_state(
    trainer: tp.Any,
    state: EasyDeLState,
    save_directory: str | None = None,
    *args,
    merge_lora_before_save: bool = False,
    **kwargs,
) -> str:
    """Save the current model state along with training arguments and README."""
    del args, kwargs
    if save_directory is None:
        step = trainer._get_current_step(state)
        directory_name = trainer.arguments._get_save_directory_milestone(step=step, create=False)
    else:
        directory_name = save_directory

    should_write_rank_zero_artifacts = not _is_remote(directory_name) or jax.process_index() == 0
    if should_write_rank_zero_artifacts:
        directory_name = _epath(directory_name)
        _log().info(f"saving state {directory_name}.")
        directory_name.mkdir(parents=True, exist_ok=True)
        trainer.arguments.save_arguments(directory_name / DEFAULT_ARGS_JSON_NAME)
        trainer._save_readme(directory_name)
    state.save_state(
        save_directory=directory_name,
        float_dtype=trainer.model.param_dtype,
        save_optimizer=trainer.arguments.save_optimizer_state,
        merge_lora_before_save=merge_lora_before_save,
    )
    return str(directory_name)


def sync_checkpointer_after_callback_save(trainer: tp.Any, step: int) -> None:
    """Mirror checkpointer bookkeeping for callback-driven saves."""
    checkpointer = getattr(trainer, "checkpointer", None)
    if checkpointer is None:
        return
    try:
        if hasattr(checkpointer, "_last_save_step"):
            checkpointer._last_save_step = int(step)
        now_factory = getattr(checkpointer, "_dt_now_injection", None)
        if callable(now_factory) and hasattr(checkpointer, "_last_save_time"):
            checkpointer._last_save_time = now_factory()
    except Exception as exc:
        _log().warning(f"Failed to synchronize checkpointer bookkeeping after save: {exc}")


def save_checkpoint_for_step(
    trainer: tp.Any,
    state: EasyDeLState,
    *,
    step: int,
    force: bool = False,
    merge_lora_before_save: bool = False,
) -> str | None:
    """Run checkpointer policy evaluation and serialize the current trainer state."""
    log = _log()
    saved_directory: list[str | None] = [None]
    saved_metadata: list[dict[str, tp.Any] | None] = [None]
    checkpointer_metadata: list[dict[str, tp.Any] | None] = [None]

    def _restore_checkpoint_metadata(checkpoint_dir: str | os.PathLike | ePathLike) -> None:
        if jax.process_index() != 0:
            return
        extra_metadata = saved_metadata[0]
        if not isinstance(extra_metadata, dict) or not extra_metadata:
            return

        metadata_path = _epath(checkpoint_dir) / "metadata.json"
        final_metadata: dict[str, tp.Any] = {}
        if metadata_path.exists():
            try:
                loaded = json.loads(metadata_path.read_text())
                if isinstance(loaded, dict):
                    final_metadata = loaded
            except Exception as exc:
                log.warning(f"Failed to read final checkpoint metadata from {metadata_path}: {exc}")

        merged_metadata = dict(final_metadata)
        merged_metadata.update(extra_metadata)
        for key in ("step", "timestamp", "is_temporary"):
            if key in final_metadata:
                merged_metadata[key] = final_metadata[key]
        if isinstance(checkpointer_metadata[0], dict):
            for key in ("step", "is_temporary"):
                if key in checkpointer_metadata[0]:
                    merged_metadata[key] = checkpointer_metadata[0][key]
        try:
            metadata_path.write_text(json.dumps(merged_metadata))
        except Exception as exc:
            log.warning(f"Failed to restore checkpoint metadata at {metadata_path}: {exc}")

    def save_callback(dest, mesh, meta, s=state):
        del mesh
        if isinstance(meta, dict):
            checkpointer_metadata[0] = dict(meta)
        dest_str = str(dest)
        if "://" in dest_str or dest_str.startswith("/") or dest_str.startswith("~"):
            full_path = dest_str
        else:
            save_directory = trainer.arguments._get_save_directory()
            save_directory_str = str(save_directory).rstrip("/") if save_directory is not None else ""
            if save_directory_str and (dest_str == save_directory_str or dest_str.startswith(f"{save_directory_str}/")):
                full_path = dest_str
            else:
                full_path = str(save_directory / dest) if save_directory is not None else dest_str
        saved_directory[0] = trainer._save_state(
            state=s,
            save_directory=full_path,
            merge_lora_before_save=merge_lora_before_save,
        )
        trainer._save_data_lane_state(full_path, step)
        if jax.process_index() == 0:
            metadata_path = _epath(full_path) / "metadata.json"
            if metadata_path.exists():
                try:
                    loaded = json.loads(metadata_path.read_text())
                    if isinstance(loaded, dict):
                        saved_metadata[0] = loaded
                except Exception as exc:
                    log.warning(f"Failed to snapshot checkpoint metadata from {metadata_path}: {exc}")

    trainer.checkpointer.on_step(
        mesh=trainer.mesh,
        pytree=None,
        step=step,
        force=force,
        true_callbacks=[save_callback],
    )
    if saved_directory[0] is not None:
        meta = checkpointer_metadata[0] if isinstance(checkpointer_metadata[0], dict) else {}
        is_temp_ckpt = bool(meta.get("is_temporary", False))
        trainer._last_saved_checkpoint = None if is_temp_ckpt else (int(step), saved_directory[0])
        _restore_checkpoint_metadata(saved_directory[0])
        trainer._cleanup_old_checkpoints()
        trainer._sync_checkpointer_after_callback_save(step=step)
        record_eyvan_checkpoint = getattr(trainer, "_record_eyvan_checkpoint", None)
        if callable(record_eyvan_checkpoint):
            record_eyvan_checkpoint(saved_directory[0], step=step, is_temporary=is_temp_ckpt)
        trainer._dispatch_callbacks("on_save", state, checkpoint_path=saved_directory[0], step=step)
    return saved_directory[0]


def maybe_remove_loaded_checkpoint(trainer: tp.Any, checkpoint_path: str) -> None:
    """Delete a checkpoint after load when explicitly requested."""
    if not getattr(trainer.arguments, "remove_ckpt_after_load", False):
        return
    log = _log()
    try:
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils as mh

            mh.sync_global_devices("easydel.remove_ckpt_after_load.before")
        if jax.process_index() == 0:
            import fsspec

            fs, plain_path = fsspec.core.url_to_fs(str(checkpoint_path))
            log.info(f"Removing checkpoint after load: {checkpoint_path}")
            fs.rm(plain_path, recursive=True)
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils as mh

            mh.sync_global_devices("easydel.remove_ckpt_after_load.after")
    except Exception as exc:
        log.warning(f"Failed to remove checkpoint after load {checkpoint_path}: {exc}")


def _checkpoint_sort_key(entry: tuple[ePathLike, dict[str, tp.Any]]) -> tuple[int, float, float, str]:
    """Sort oldest checkpoints first using metadata step/timestamp, falling back to metadata.json mtime."""
    path, metadata = entry
    raw_step = metadata.get("step")
    step_val: int | None = None
    if raw_step is not None and not isinstance(raw_step, bool):
        try:
            step_val = int(raw_step)
        except (TypeError, ValueError):
            step_val = None
    if step_val is None:
        name = getattr(path, "name", str(path).rstrip("/").rsplit("/", 1)[-1])
        if name.startswith("run-") and name[4:].isdigit():
            step_val = int(name[4:])
    raw_ts = metadata.get("timestamp")
    ts_val = 0.0
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        ts_val = float(raw_ts)
    elif isinstance(raw_ts, str):
        try:
            ts_val = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
        except ValueError:
            try:
                ts_val = float(raw_ts)
            except ValueError:
                ts_val = 0.0
    mtime_val = 0.0
    try:
        mtime_val = float((path / "metadata.json").stat().get("mtime", 0) or 0)
    except Exception:
        try:
            mtime_val = float(path.stat().get("mtime", 0) or 0)
        except Exception:
            mtime_val = 0.0
    if step_val is not None:
        return (1, float(step_val), ts_val or mtime_val, str(path))
    return (0, ts_val or mtime_val, mtime_val, str(path))


def cleanup_old_checkpoints(trainer: tp.Any) -> None:
    """Clean up old permanent checkpoints based on ``save_total_limit``."""
    raw_save_dir = trainer.arguments._get_save_directory()
    if raw_save_dir is None:
        return
    save_dir = _epath(raw_save_dir)
    if _is_remote(save_dir) and jax.process_index() != 0:
        return
    if trainer.arguments.save_total_limit is None:
        return

    from spectrax.serialization import read_checkpoint_metadata

    if not (save_dir.is_dir() or save_dir.exists()):
        return

    checkpoint_entries: list[tuple[ePathLike, dict[str, tp.Any]]] = []
    for path in save_dir.glob("run-*"):
        if path.is_dir() and (path / "metadata.json").exists():
            try:
                metadata = read_checkpoint_metadata(str(path))
                if not metadata.get("is_temporary", False):
                    checkpoint_entries.append((path, metadata if isinstance(metadata, dict) else {}))
            except Exception:
                continue

    limit = int(trainer.arguments.save_total_limit)
    if len(checkpoint_entries) <= limit:
        return

    checkpoint_entries.sort(key=_checkpoint_sort_key)
    to_delete = [path for path, _ in (checkpoint_entries if limit <= 0 else checkpoint_entries[:-limit])]
    log = _log()
    for old_checkpoint in to_delete:
        log.info(f"Queueing old permanent checkpoint for deletion: {old_checkpoint}")
        trainer.checkpointer._queue_checkpoint_removal(str(old_checkpoint))


def save_readme(trainer: tp.Any, save_directory) -> None:
    """Save training information as README.md in checkpoint directory."""
    (_epath(save_directory) / "README.md").write_text(trainer._get_information())


def save_pretrained(
    trainer: tp.Any,
    state: EasyDeLState,
    save_directory: str | None = None,
    to_torch: bool = False,
    easystate_to_huggingface_model_kwargs: dict | None = None,
    torch_save_pretrained_kwargs: dict | None = None,
):
    """Save the model in either EasyDeL state format or PyTorch format."""
    save_dir = _epath(save_directory or trainer.arguments.get_path())
    if to_torch:
        return trainer._save_to_torch(
            state=state,
            save_directory=save_dir,
            easystate_to_huggingface_model_kwargs=easystate_to_huggingface_model_kwargs,
            torch_save_pretrained_kwargs=torch_save_pretrained_kwargs,
        )
    checkpoint_path = trainer._save_state(
        state=state,
        save_directory=save_dir,
        merge_lora_before_save=trainer.arguments.merge_lora_before_save,
    )
    trainer._dispatch_callbacks("on_save", state, checkpoint_path=checkpoint_path)
    return checkpoint_path


def save_to_torch(
    trainer: tp.Any,
    state: EasyDeLState,
    save_directory: str | os.PathLike,
    easystate_to_huggingface_model_kwargs: dict | None = None,
    torch_save_pretrained_kwargs: dict | None = None,
):
    """Convert the JAX model to a PyTorch HuggingFace model and save it."""
    hf_model = state.model.to_torch(**(easystate_to_huggingface_model_kwargs or {}))
    trainer._save_readme(save_directory)
    hf_model.save_pretrained(save_directory, **(torch_save_pretrained_kwargs or {}))
    return hf_model


def create_hf_model_config(state: EasyDeLState, model_config, model_type):
    """Create a HuggingFace ``AutoConfig`` populated from the EasyDeL model config."""
    from transformers import AutoConfig

    hf_model_config = AutoConfig.for_model(model_type=model_type)
    unsafe_dict = state.unsafe_dict(model_config.__dict__)
    for k, v in unsafe_dict.items():
        if not k.startswith("_") and k in hf_model_config.__dict__ and k != "torch_dtype":
            if isinstance(v, str) and v.isnumeric():
                v = int(float(v)) if float(v).is_integer() else float(v)
            setattr(hf_model_config, k, v)
    return hf_model_config


def _log_graceful_interruption(exc: Exception) -> bool:
    """Log warning for recognized graceful interruption exceptions; return True if recognized."""
    log = _log()
    if isinstance(exc, KeyboardInterrupt):
        log.warning("KeyboardInterrupt: Training interrupted. Saving current state...")
        return True
    if isinstance(exc, EasyDeLTimerError):
        log.warning("Training reached maximum time limit. Saving current state...")
        return True
    if isinstance(exc, EasyDeLBreakRequest):
        log.warning(f"Training stopped early via break request ({exc}). Saving current state...")
        return True
    return isinstance(exc, EasyDeLPreemptionSignal)


def prepare_training_output(trainer: tp.Any, state: EasyDeLState, run_exception: Exception | None = None):
    """Finalize training by handling exceptions and saving the last checkpoint."""
    if run_exception is not None and not _log_graceful_interruption(run_exception):
        if trainer._is_memory_oom_exception(run_exception):
            raise run_exception
        raise RuntimeError(f"EasyDeL Runtime dumped due to {run_exception!s}") from run_exception

    checkpoint_path = "SAVING_SKIPPED"
    filename = None

    if trainer._preemption_checkpoint_path is not None:
        checkpoint_path = str(trainer._preemption_checkpoint_path)
        filename = str(trainer._preemption_checkpoint_path)
    elif trainer.arguments.do_last_save and not isinstance(run_exception, EasyDeLPreemptionSignal):
        current_step = int(jax.device_get(state.step))
        last_saved = getattr(trainer, "_last_saved_checkpoint", None)
        if last_saved is not None and last_saved[0] == current_step:
            filename = last_saved[1]
        else:
            filename = trainer._save_checkpoint_for_step(
                state=state,
                step=current_step,
                force=True,
                merge_lora_before_save=trainer.arguments.merge_lora_before_save,
            )
        if filename is not None:
            checkpoint_path = str(filename)
            if trainer.arguments.save_directory is not None and os.path.dirname(checkpoint_path) == "":
                checkpoint_path = str(_epath(trainer.arguments.save_directory) / checkpoint_path)

    if run_exception is None and not getattr(trainer, "_train_end_callbacks_dispatched", False):
        trainer._train_end_callbacks_dispatched = True
        trainer._dispatch_callbacks("on_train_end", state, checkpoint_path=checkpoint_path)

    return TrainerOutput(
        state=state,
        mesh=trainer.mesh,
        checkpoint_path=str(checkpoint_path),
        last_save_file_name=filename,
    )


def handle_training_interruption(trainer: tp.Any, state: EasyDeLState, exception: Exception):
    """Handle training interruption gracefully."""
    if not _log_graceful_interruption(exception):
        raise RuntimeError("EasyDeL Runtime dumped") from exception
    return trainer._prepare_training_output(state=state, run_exception=exception)


def should_enable_tpu_preemption_checkpointing(trainer: tp.Any) -> bool:
    """Return whether TPU preemption-triggered checkpointing is enabled."""
    if not trainer.arguments.save_tpu_preemption_checkpoints:
        return False
    try:
        return jax.default_backend() == "tpu"
    except Exception:
        return False


def should_save_tpu_preemption_checkpoint(trainer: tp.Any, step: int) -> bool:
    """Return True when JAX's preemption sync service reaches a safe save step."""
    if not trainer._should_enable_tpu_preemption_checkpointing():
        return False
    if trainer._tpu_preemption_sync_available is False:
        return False
    try:
        from jax.experimental import multihost_utils

        should_save = bool(multihost_utils.reached_preemption_sync_point(int(step)))
        trainer._tpu_preemption_sync_available = True
        return should_save
    except RuntimeError as exc:
        trainer._tpu_preemption_sync_available = False
        _log().warning_once(
            "TPU preemption checkpointing requested but JAX preemption sync is unavailable. "
            "Ensure `jax_enable_preemption_service` is enabled before distributed initialization. "
            f"Disabling feature for this run. Original error: {exc}"
        )
        return False


def save_tpu_preemption_checkpoint(trainer: tp.Any, state: EasyDeLState, step: int) -> str | None:
    """Save a coordinated TPU preemption checkpoint using standard trainer naming."""
    from jax.experimental import multihost_utils

    sync_prefix = f"tpu-preemption-save-{int(step)}"
    multihost_utils.sync_global_devices(sync_prefix + "-start")
    saved_path = trainer._save_checkpoint_for_step(
        state=state,
        step=step,
        force=True,
        merge_lora_before_save=getattr(trainer.arguments, "merge_lora_before_tpu_preemption_save", False),
    )
    multihost_utils.sync_global_devices(sync_prefix + "-done")
    if saved_path is not None:
        trainer._preemption_checkpoint_path = saved_path
    return saved_path


def install_eyvan_preemption_handler() -> None:
    """Install Eyvan's idempotent ``SIGUSR1``/``SIGTERM`` graceful preemption handler without raising."""
    try:
        from easydel.utils.eyvan_helpers import install_preemption_handler

        install_preemption_handler()
    except Exception as exc:
        _debug(f"Failed to install Eyvan preemption handler: {exc}")


def uninstall_eyvan_preemption_handler() -> None:
    """Uninstall Eyvan's graceful preemption signal handler without raising."""
    try:
        from easydel.utils.eyvan_helpers import uninstall_preemption_handler

        uninstall_preemption_handler()
    except Exception as exc:
        _debug(f"Failed to uninstall Eyvan preemption handler: {exc}")


def resolve_eyvan_resume_checkpoint_uri() -> str | None:
    """Return an explicit Eyvan reclaimed-attempt resume checkpoint URI, or ``None``."""
    try:
        from easydel.utils.eyvan_helpers import resume_checkpoint_uri

        uri = resume_checkpoint_uri()
    except Exception as exc:
        _debug(f"Failed to resolve Eyvan resume checkpoint URI: {exc}")
        return None
    return uri.strip() or None if isinstance(uri, str) else None


def discover_resume_checkpoint_path(trainer: tp.Any) -> tuple[str | None, bool, bool]:
    """Resolve ``(checkpoint_path, resumed_from_eyvan, discovery_failed)`` during trainer initialization."""
    eyvan_resume_uri = trainer._resolve_eyvan_resume_checkpoint_uri()
    if eyvan_resume_uri is not None:
        resolved_uri = eyvan_resume_uri
        try:
            from spectrax.serialization import find_latest_checkpoint

            latest_child = find_latest_checkpoint(eyvan_resume_uri)
            if isinstance(latest_child, str) and latest_child.strip():
                resolved_uri = latest_child.strip()
        except Exception:
            pass
        return resolved_uri, True, False

    if not getattr(trainer.arguments, "resume_if_possible", False):
        return None, False, False

    try:
        from spectrax.serialization import find_latest_checkpoint

        save_dir = trainer.arguments._get_save_directory(create=False)
        if save_dir is None:
            return None, False, False
        return find_latest_checkpoint(str(save_dir)), False, False
    except Exception as exc:
        _log().warning(f"Checkpoint discovery failed: {exc}. Starting fresh training.")
        return None, False, True


def can_use_multihost_collectives() -> bool:
    """Return ``True`` when the active JAX backend supports multi-host collectives safely."""
    try:
        return jax.default_backend() != "cpu"
    except Exception:
        return False


def coordinate_eyvan_reclaim_notice_multihost(trainer: tp.Any, *, step: int, local_notice: tp.Any) -> tp.Any:
    """Synchronize an Eyvan reclaim decision and notice payload across all JAX hosts."""
    from easydel.utils.eyvan_helpers import _parse_preemption_notice_payload, _serialize_preemption_notice

    try:
        from jax.experimental import multihost_utils

        local_flag = np.asarray(1 if local_notice is not None else 0, dtype=np.int32)
        flags = np.asarray(multihost_utils.process_allgather(local_flag))
        if not bool(np.any(flags != 0)):
            return None

        source_rank = int(np.flatnonzero(flags != 0)[0])
        is_source = int(jax.process_index()) == source_rank
        encoded = (
            json.dumps(_serialize_preemption_notice(local_notice), sort_keys=True).encode("utf-8")
            if is_source and local_notice is not None
            else b""
        )
        synced_len = int(
            np.asarray(
                multihost_utils.broadcast_one_to_all(np.asarray(len(encoded), dtype=np.int64), is_source=is_source)
            )
        )
        if synced_len > 0:
            buf = np.zeros((synced_len,), dtype=np.uint8)
            if is_source and encoded:
                buf[:] = np.frombuffer(encoded, dtype=np.uint8)
            synced_buf = np.asarray(
                multihost_utils.broadcast_one_to_all(buf, is_source=is_source),
                dtype=np.uint8,
            )
            if is_source and local_notice is not None:
                return local_notice
            decoded = json.loads(synced_buf.tobytes().decode("utf-8"))
            if isinstance(decoded, dict):
                return _parse_preemption_notice_payload(decoded)
        return local_notice or _parse_preemption_notice_payload({"reason": "reclaim"})
    except Exception as exc:
        trainer._eyvan_reclaim_multihost_sync_available = False
        _log().warning_once(
            f"Eyvan multi-host reclaim coordination unavailable at step {step} "
            f"({type(exc).__name__}: {exc}); suppressing uncoordinated host-local reclaim to prevent deadlock."
        )
        return None


def should_save_eyvan_reclaim_checkpoint(trainer: tp.Any, step: int) -> tp.Any:
    """Return an active Eyvan :class:`PreemptionNotice` when this step must checkpoint and exit."""
    from easydel.utils.eyvan_helpers import preemption_notice

    try:
        local_notice = preemption_notice()
    except Exception as exc:
        _debug(f"Failed to read Eyvan preemption notice at step {step}: {exc}")
        local_notice = None

    if jax.process_count() <= 1:
        return local_notice

    has_eyvan_env = bool(os.environ.get("EYVAN_RECLAIM_NOTICE_PATH") or os.environ.get("EYVAN_WORKLOAD_ID"))
    if (
        not has_eyvan_env
        or not trainer._can_use_multihost_collectives()
        or getattr(trainer, "_eyvan_reclaim_multihost_sync_available", None) is False
    ):
        if local_notice is not None:
            _log().warning_once(
                "Ignoring uncoordinated host-local Eyvan reclaim signal at step %d on multi-host mesh "
                "(multi-host collective coordination unavailable) to prevent collective deadlock.",
                int(step),
            )
        return None

    return trainer._coordinate_eyvan_reclaim_notice_multihost(step=step, local_notice=local_notice)


def resolve_eyvan_reclaim_checkpoint_target(trainer: tp.Any, notice: tp.Any) -> tuple[str | None, bool]:
    """Resolve ``(target_directory, is_override)`` for an Eyvan graceful reclaim checkpoint."""
    raw_save_dir = getattr(trainer.arguments, "save_directory", None)
    save_dir = (str(raw_save_dir).strip() if isinstance(raw_save_dir, str | os.PathLike) else "") or None
    raw_notice_uri = getattr(notice, "checkpoint_uri", None)
    notice_uri = raw_notice_uri.strip() if isinstance(raw_notice_uri, str) and raw_notice_uri.strip() else None

    if save_dir is not None and _is_remote(save_dir):
        return save_dir, False
    if notice_uri is not None:
        return notice_uri, True
    if save_dir is not None:
        return save_dir, False

    resolver = getattr(trainer.arguments, "resolve_eyvan_storage_path", None)
    if callable(resolver):
        run_name = None
        resolve_run_name = getattr(trainer.arguments, "resolve_eyvan_run_name", None)
        if callable(resolve_run_name):
            try:
                run_name = resolve_run_name(trainer=trainer, model=getattr(trainer, "_model", None))
            except Exception:
                run_name = None
        if not run_name:
            raw_name = getattr(trainer.arguments, "model_name", None) or "easydel-reclaim"
            run_name = str(raw_name).strip().replace("/", "-") or "easydel-reclaim"
        try:
            resolved = resolver("checkpoints", run_name)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip(), True
        except Exception as exc:
            _debug(f"Best-effort Eyvan storage fallback unavailable for reclaim checkpoint: {exc}")

    return None, False


def save_eyvan_reclaim_checkpoint(
    trainer: tp.Any,
    *,
    state: EasyDeLState,
    step: int,
    notice: tp.Any,
) -> str | None:
    """Save a forced coordinated checkpoint for an active Eyvan reclaim notice."""
    target_dir, is_override = trainer._resolve_eyvan_reclaim_checkpoint_target(notice)
    if target_dir is None:
        _log().warning(
            f"Eyvan reclaim active at step {int(step)}, but no save_directory, notice.checkpoint_uri, "
            "or Eyvan storage bucket is available; skipping checkpoint save."
        )
        return None

    use_sync = jax.process_count() > 1 and trainer._can_use_multihost_collectives()
    sync_prefix = f"eyvan-reclaim-save-{int(step)}"

    def _maybe_sync(phase: str) -> None:
        if not use_sync:
            return
        try:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices(f"{sync_prefix}-{phase}")
        except Exception as exc:
            _debug(f"Eyvan reclaim {phase}-save device sync skipped: {exc}")

    _maybe_sync("start")
    merge_lora = bool(
        getattr(
            trainer.arguments,
            "merge_lora_before_tpu_preemption_save",
            getattr(trainer.arguments, "merge_lora_before_save", False),
        )
    )
    prev_checkpointer = getattr(trainer, "checkpointer", None)
    swapped_checkpointer = False
    resolved_target = target_dir
    if is_override and "://" not in resolved_target and not resolved_target.startswith(("/", "~")):
        resolved_target = os.path.abspath(resolved_target)

    def _direct_save() -> str:
        direct_dir = str(_epath(resolved_target) / f"run-{int(step)}")
        path = trainer._save_state(state=state, save_directory=direct_dir, merge_lora_before_save=merge_lora)
        trainer._save_data_lane_state(path, int(step))
        trainer._record_eyvan_checkpoint(path, step=int(step), is_temporary=False)
        return path

    saved_path: str | None = None
    try:
        if is_override:
            try:
                from spectrax.serialization import Checkpointer

                trainer.checkpointer = Checkpointer(base_path=resolved_target, save_interval=None, step_policies=[])
                swapped_checkpointer = True
            except Exception as exc:
                _debug(f"Failed to construct override Checkpointer for {resolved_target}: {exc}")
        elif prev_checkpointer is None:
            create_ckpt = getattr(trainer, "_create_checkpointer", None)
            if callable(create_ckpt):
                try:
                    trainer.checkpointer = create_ckpt()
                    swapped_checkpointer = True
                except Exception as exc:
                    _debug(f"Failed to lazily construct Checkpointer during reclaim save: {exc}")

        if getattr(trainer, "checkpointer", None) is not None or not is_override:
            try:
                saved_path = trainer._save_checkpoint_for_step(
                    state=state,
                    step=int(step),
                    force=True,
                    merge_lora_before_save=merge_lora,
                )
            except Exception as exc:
                if not is_override:
                    raise
                _debug(
                    f"Checkpointer reclaim save to {resolved_target} failed ({exc}); falling back to direct _save_state."
                )
                saved_path = _direct_save()
        else:
            saved_path = _direct_save()
    finally:
        if swapped_checkpointer:
            trainer.checkpointer = prev_checkpointer

    _maybe_sync("done")

    if saved_path is not None:
        saved_path_str = str(saved_path)
        if "://" not in saved_path_str and os.path.dirname(saved_path_str) == "":
            base = resolved_target if is_override else trainer.arguments._get_save_directory(create=False)
            if base is not None:
                saved_path_str = str(_epath(base) / saved_path_str)
        saved_path = saved_path_str
        trainer._preemption_checkpoint_path = saved_path
    return saved_path


def handle_eyvan_reclaim_preemption(
    trainer: tp.Any,
    *,
    state: EasyDeLState,
    step: int,
    notice: tp.Any,
) -> EasyDeLPreemptionSignal:
    """Log, checkpoint, acknowledge, flush Eyvan tracking, and return a preemption signal."""
    from easydel.utils.eyvan_helpers import acknowledge_checkpoint

    log = _log()
    trainer._eyvan_reclaim_notice = notice
    requested_by = getattr(notice, "requested_by", None) or "unknown"
    reason = getattr(notice, "reason", None) or "reclaim"
    policy = getattr(notice, "policy", None) or "requeue"
    try:
        remaining_s = max(0.0, float(getattr(notice, "remaining_seconds", 0.0)))
    except Exception:
        remaining_s = 0.0

    if jax.process_index() == 0 or getattr(trainer.arguments, "log_all_workers", False):
        log.warning(
            f"Eyvan reclaim notice active at step {int(step)} "
            f"(requested_by={requested_by}, reason={reason}, "
            f"remaining_seconds={remaining_s:.1f}s, policy={policy}). "
            "Saving coordinated checkpoint and exiting gracefully."
        )

    saved_path: str | None = None
    save_error: Exception | None = None
    try:
        saved_path = trainer._save_eyvan_reclaim_checkpoint(state=state, step=int(step), notice=notice)
    except Exception as exc:
        save_error = exc
        log.error(f"Failed to save Eyvan reclaim checkpoint at step {int(step)}: {exc}")

    if saved_path is not None:
        try:
            acknowledge_checkpoint(saved_path, step=int(step))
        except Exception as exc:
            log.warning(f"Failed to acknowledge Eyvan reclaim checkpoint {saved_path}: {exc}")

    reclaim_summary: dict[str, tp.Any] = {
        "reclaim_step": int(step),
        "reclaimed_by": str(requested_by),
        "reclaim_reason": str(reason),
        "reclaim_policy": str(policy),
    }
    if saved_path is not None:
        reclaim_summary["reclaim_checkpoint"] = str(saved_path)
    elif save_error is not None:
        reclaim_summary["reclaim_checkpoint_error"] = f"{type(save_error).__name__}: {save_error}"

    trainer._eyvan_finish_status = "aborted"
    trainer._record_eyvan_summary_payload(reclaim_summary)
    active_run = trainer._has_active_eyvan_run()
    if active_run is not None and hasattr(active_run, "flush"):
        try:
            active_run.flush()
        except Exception as exc:
            _debug(f"Failed to flush Eyvan run on reclaim exit: {exc}")

    path_part = f", path={saved_path}" if saved_path is not None else ""
    verb = "checkpoint saved" if saved_path is not None else "requested"
    return EasyDeLPreemptionSignal(
        f"Eyvan reclaim {verb} at step {int(step)} "
        f"(requested_by={requested_by}, reason={reason}, policy={policy}{path_part})"
    )
