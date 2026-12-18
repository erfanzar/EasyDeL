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
"""CLI script to convert a HuggingFace PyTorch checkpoint into an EasyDeL checkpoint."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
from eformer.loggings import get_logger
from eformer.paths import ePath

# Eagerly import easydel.modules so custom families register configs with transformers.AutoConfig.
import easydel.modules  # noqa: F401
from easydel.infra.factory import TaskType as RegistryTaskType
from easydel.modules.auto.auto_configuration import IMAGE_TEXT_TO_TEXT_MODEL_TYPES as IMAGE_TEXT_TO_TEXT_MODEL_TYPES
from easydel.modules.auto.auto_configuration import infer_task_from_config

try:
    from . import _hf_common as _common
    from ._hf_common import enable_hf_fast_transfer
except ImportError:  # direct script execution
    import _hf_common as _common  # type: ignore
    from _hf_common import enable_hf_fast_transfer  # type: ignore

logger = get_logger("Convertor")

TaskType = Literal[
    "auto",
    "causal_lm",
    "seq2seq",
    "speech_seq2seq",
    "image_text_to_text",
    "zero_shot_image_classification",
    "sequence_classification",
    "diffusion_lm",
    "base",
    "vision",
    "any_to_any",
]
ConvertMode = Literal["sequential", "from_pretrained"]
TorchStreamingCache = Literal["hf_cache", "temp"]

_RT = RegistryTaskType
_TASK_TABLE: tuple[tuple[RegistryTaskType, TaskType, str], ...] = (
    (_RT.CAUSAL_LM, "causal_lm", "AutoEasyDeLModelForCausalLM"),
    (_RT.SEQUENCE_TO_SEQUENCE, "seq2seq", "AutoEasyDeLModelForSeq2SeqLM"),
    (_RT.SPEECH_SEQUENCE_TO_SEQUENCE, "speech_seq2seq", "AutoEasyDeLModelForSpeechSeq2Seq"),
    (_RT.IMAGE_TEXT_TO_TEXT, "image_text_to_text", "AutoEasyDeLModelForImageTextToText"),
    (
        _RT.ZERO_SHOT_IMAGE_CLASSIFICATION,
        "zero_shot_image_classification",
        "AutoEasyDeLModelForZeroShotImageClassification",
    ),
    (_RT.SEQUENCE_CLASSIFICATION, "sequence_classification", "AutoEasyDeLModelForSequenceClassification"),
    (_RT.DIFFUSION_LM, "diffusion_lm", "AutoEasyDeLModelForDiffusionLM"),
    (_RT.BASE_MODULE, "base", "AutoEasyDeLModel"),
    (_RT.BASE_VISION, "vision", "AutoEasyDeLVisionModel"),
    (_RT.ANY_TO_ANY, "any_to_any", "AutoEasyDeLAnyToAnyModel"),
)
_TASK_TO_CLI: dict[RegistryTaskType, TaskType] = {rt: cli for rt, cli, _ in _TASK_TABLE}
_TASK_TO_AUTO_ATTR: dict[str, str] = {cli: attr for _, cli, attr in _TASK_TABLE}
_DTYPE_MAP = {
    "bf16": jnp.bfloat16,
    "bfloat16": jnp.bfloat16,
    "fp16": jnp.float16,
    "float16": jnp.float16,
    "f16": jnp.float16,
    "fp32": jnp.float32,
    "float32": jnp.float32,
    "f32": jnp.float32,
}
_METADATA_FILES = tuple(
    "config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json processor_config.json chat_template.json".split()
)
_PREPROCESSING_ARTIFACTS = (
    ("AutoProcessor", "processor"),
    ("AutoTokenizer", "tokenizer"),
    ("AutoImageProcessor", "image processor"),
    ("AutoFeatureExtractor", "feature extractor"),
)


def _infer_task_from_hf_config(config) -> TaskType:
    """Infer converter CLI task from a HuggingFace config or mapping (defaults to ``causal_lm``)."""
    task = infer_task_from_config(config, conditional_generation_task=RegistryTaskType.CAUSAL_LM)
    return _TASK_TO_CLI.get(task, "causal_lm") if task is not None else "causal_lm"


def _import_easydel_family(meta_source: str) -> None:
    """Import the EasyDeL family package for a local ``config.json`` so its AutoConfig registration runs."""
    try:
        model_type = json.loads((Path(str(meta_source)) / "config.json").read_text()).get("model_type")
    except (OSError, ValueError):
        return
    if not isinstance(model_type, str) or not model_type.isidentifier():
        return
    parts = model_type.split("_")
    for length in range(len(parts), 0, -1):
        candidate = "_".join(parts[:length])
        try:
            importlib.import_module(f"easydel.modules.{candidate}")
            return
        except ModuleNotFoundError as exc:
            if exc.name != f"easydel.modules.{candidate}":
                raise


def _parse_dtype(value: str):
    if (v := value.strip().lower()) not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {value!r}. Use one of: {', '.join(sorted(_DTYPE_MAP))}")
    return _DTYPE_MAP[v]


def _parse_str_list(value: str, *, expected_len: int | None = None) -> tuple[str, ...]:
    parts = tuple(p.strip() for p in value.split(",") if p.strip())
    if expected_len is not None and len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} items, got {len(parts)}: {value!r}")
    return parts


def _parse_int_list(value: str, *, expected_len: int | None = None) -> tuple[int, ...]:
    try:
        ints = tuple(int(p) for p in _parse_str_list(value))
    except ValueError as exc:
        raise ValueError(f"Expected comma-separated ints, got {value!r}") from exc
    if expected_len is not None and len(ints) != expected_len:
        raise ValueError(f"Expected {expected_len} ints, got {len(ints)}: {value!r}")
    return ints


@dataclass
class ConvertArgs:
    """CLI argument schema for converting a HuggingFace checkpoint to EasyDeL format."""

    source: str = _common.arg_field(help="HF repo id (e.g. meta-llama/Llama-3.1-8B) or local path")
    out: str = _common.arg_field(help="Output directory (local path; GCSFuse mount works)")
    repo_id: str | None = _common.arg_field(None, help="Optional: HF repo id to push to (e.g. EasyDeL/my-easydel)")
    push_to_hub: bool = _common.arg_field(True, help="When --repo-id is set, push the converted folder to HF Hub.")
    task: TaskType = field(default="auto", metadata={"help": "Model task (controls AutoEasyDeLModel* class)"})
    convert_mode: ConvertMode = field(default="sequential", metadata={"help": "sequential or from_pretrained"})
    torch_streaming_cache: TorchStreamingCache = field(default="hf_cache", metadata={"help": "hf_cache or temp"})
    torch_streaming_tmp_dir: str | None = _common.arg_field(None, help="Parent directory for temp shard downloads")
    tensorstore_chunk_bytes: int = _common.arg_field(2_147_483_648, help="Max target TensorStore chunk size (bytes)")
    resume: bool = _common.arg_field(False, help="Reuse existing checkpoint in --out, fetching only missing tensors")
    dtype: str = _common.arg_field("bf16", help="Compute dtype (bf16|fp16|fp32)")
    param_dtype: str = _common.arg_field("bf16", help="Param dtype (bf16|fp16|fp32)")
    sharding_axis_dims: str = _common.arg_field("1,1,-1,1,1,1", help="6D mesh dims: pp,dp,fsdp,ep,tp,sp (-1 for auto)")
    sharding_axis_names: str = _common.arg_field("pp,dp,fsdp,ep,tp,sp", help="6 axis names: pp,dp,fsdp,ep,tp,sp")
    auto_shard_model: bool = _common.arg_field(True, help="Enable/disable automatic sharding")
    cache_dir: str | None = _common.arg_field(None, help="HF cache directory")
    revision: str | None = _common.arg_field(None, help="HF revision/branch/tag/commit")
    token: str | None = _common.arg_field(None, help="HF token (or rely on HF_TOKEN / `hf auth login`)")
    local_files_only: bool = _common.arg_field(False, help="Do not try to download from HF Hub")
    force_download: bool = _common.arg_field(False, help="Force re-download from HF Hub")
    trust_remote_code: bool = _common.arg_field(False, help="Pass trust_remote_code=True to HF loaders")
    enable_hf_transfer: bool = _common.arg_field(False, help="Enable accelerated HF downloads (hf_transfer/hf_xet)")


def main(argv: list[str] | None = None) -> None:
    """Convert a HuggingFace PyTorch checkpoint to EasyDeL format and optionally push to HF Hub."""
    args = _common.parse_cli(
        ConvertArgs, "Convert a HuggingFace PyTorch checkpoint to EasyDeL and optionally push to Hub.", argv
    )
    if args.enable_hf_transfer and (warn := enable_hf_fast_transfer()):
        logger.warning(warn)

    out_dir = ePath(str(args.out)) if _common.is_remote_uri(args.out) else Path(args.out).expanduser().resolve()
    if isinstance(out_dir, Path):
        out_dir.mkdir(parents=True, exist_ok=True)

    import transformers

    import easydel as ed
    from easydel.infra.mixins.bridge import stage_remote_metadata

    hf_kwargs = {
        k: v
        for k in ("cache_dir", "revision", "token", "local_files_only", "force_download", "trust_remote_code")
        if (v := getattr(args, k)) is not None
    }
    common_kw = {
        "dtype": _parse_dtype(args.dtype),
        "param_dtype": _parse_dtype(args.param_dtype),
        "sharding_axis_dims": _parse_int_list(args.sharding_axis_dims, expected_len=6),
        "sharding_axis_names": _parse_str_list(args.sharding_axis_names, expected_len=6),
        "torch_streaming_cache": args.torch_streaming_cache,
        "torch_streaming_tmp_dir": args.torch_streaming_tmp_dir,
        **hf_kwargs,
    }

    meta_source, _staged_meta = stage_remote_metadata(args.source, filenames=_METADATA_FILES)
    _import_easydel_family(meta_source)
    config = transformers.AutoConfig.from_pretrained(meta_source, **hf_kwargs)
    task = _infer_task_from_hf_config(config) if args.task == "auto" else args.task
    logger.info(f"Task: {task}")
    model_cls = getattr(ed, _TASK_TO_AUTO_ATTR[task])

    for auto_attr, label in _PREPROCESSING_ARTIFACTS:
        try:
            getattr(transformers, auto_attr).from_pretrained(meta_source, **hf_kwargs).save_pretrained(str(out_dir))
        except Exception as exc:
            logger.warning(f"Skipping {label}: {type(exc).__name__}: {exc}")

    if args.convert_mode == "sequential":
        from easydel.infra.base_module import EasyDeLBaseModule

        type("Base", (EasyDeLBaseModule,), {"_model_task": model_cls.model_task}).huggingface_to_easydel_sequential(
            pretrained_model_name_or_path=args.source,
            save_directory=str(out_dir),
            output_repo_id=args.repo_id,
            tensorstore_chunk_bytes=args.tensorstore_chunk_bytes,
            resume=args.resume,
            verbose=True,
            **common_kw,
        )
        if args.repo_id and args.push_to_hub:
            from huggingface_hub import HfApi

            api = HfApi(token=args.token)
            api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, token=args.token)
            api.upload_folder(folder_path=str(out_dir), repo_id=args.repo_id, repo_type="model")
    else:
        model = model_cls.from_pretrained(
            args.source, auto_shard_model=args.auto_shard_model, from_torch=True, **common_kw
        )
        save_kw = (
            {"push_to_hub": True, "repo_id": args.repo_id, "token": True if args.token is None else args.token}
            if (args.repo_id and args.push_to_hub)
            else {}
        )
        model.save_pretrained(str(out_dir), **save_kw)

    logger.info(f"Done. Saved to: {out_dir}")
    if args.repo_id and args.push_to_hub:
        logger.info(f"Pushed to: {args.repo_id}")


if __name__ == "__main__":
    main()
