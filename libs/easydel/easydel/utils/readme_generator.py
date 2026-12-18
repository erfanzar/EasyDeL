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
"""Utilities for generating HuggingFace model cards and training-run README files."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from eformer.loggings import get_logger
from eformer.paths import ePath
from jinja2 import Environment, FileSystemLoader, TemplateNotFound

DEFAULT_MODEL_CARD_TEMPLATE_NAME = "README.md.jinja"
logger = get_logger(__name__)


def _collapse_extra_blank_lines(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n"))


def _get_default_easydel_version() -> str:
    with contextlib.suppress(Exception):
        from importlib.metadata import version as pkg_version

        return pkg_version("easydel")
    candidates = [Path(__file__).resolve().parents[1] / "__init__.py"]
    with contextlib.suppress(Exception):
        if (spec := importlib.util.find_spec("easydel")) and spec.origin:
            candidates.insert(0, Path(spec.origin))
    for path in candidates:
        with contextlib.suppress(Exception):
            if m := re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", path.read_text(encoding="utf-8"), re.M):
                return m.group(1)
    return "unknown"


def _slugify(value: str) -> str:
    return re.sub(r"-{2,}", "-", re.sub(r"[\s_]+", "-", str(value).strip().lower()))


def _normalize_identifier(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[\s\-]+", "_", str(value).strip().lower()))


# (display_name, slugs, AutoEasyDeL<suffix> or None, pipeline_tag or None)
_TASK_SPECS: tuple[tuple[str, str, str | None, str | None], ...] = (
    ("CausalLM", "causallm causal-lm causal-language-model", "ModelForCausalLM", "text-generation"),
    (
        "SequenceClassification",
        "sequenceclassification sequence-classification",
        "ModelForSequenceClassification",
        "text-classification",
    ),
    ("ImageTextToText", "image-text-to-text", "ModelForImageTextToText", "image-to-text"),
    ("Seq2SeqLM", "sequence-to-sequence", "ModelForSeq2SeqLM", "text2text-generation"),
    ("SpeechSeq2Seq", "speech-sequence-to-sequence", "ModelForSpeechSeq2Seq", "automatic-speech-recognition"),
    (
        "ZeroShotImageClassification",
        "zero-shot-image-classification",
        "ModelForZeroShotImageClassification",
        "zero-shot-image-classification",
    ),
    ("DiffusionLM", "diffusion-language-model", "ModelForDiffusionLM", None),
    ("Base", "base-module", "Model", None),
    ("Vision", "vision-module", "VisionModel", None),
    ("AnyToAny", "any-to-any", "AnyToAnyModel", None),
    ("Auto", "auto-bind", None, None),
)
_TASK_DISPLAY_BY_SLUG = {s: d for d, slugs, _, _ in _TASK_SPECS for s in slugs.split()}
_AUTO_CLASS_BY_TASK_DISPLAY = {d: f"AutoEasyDeL{c}" for d, _, c, _ in _TASK_SPECS if c}
_PIPELINE_TAG_BY_TASK_DISPLAY = {d: t for d, _, _, t in _TASK_SPECS if t}

_ATTN_PAIRS = (
    ("AUTO", "auto"),
    ("VANILLA", "vanilla"),
    ("SDPA", "sdpa"),
    ("CUDNN", "cudnn"),
    ("BLOCKWISE", "blockwise"),
    ("FLASH_ATTN2", "flash flash_attn flash_attention flashattn flash_attn2 flash_attention2 flashattn2"),
    ("SPLASH", "blocksparse splash_attn splash_attention"),
    ("RING", "ring ring_attn ring_attention"),
    ("CUDA_FLASH_ATTN2", "cuda_flash_attn2"),
    ("PAGED_ATTENTION", "page_attention"),
    ("PAGED_FLASH_ATTENTION", "paged_flash_attention"),
    ("UNIFIED_ATTENTION", "unified_attention"),
    ("RAGGED_PAGE_ATTENTION_V3", "paged paged_attn paged_attention ragged_page_attention_v3"),
    ("RAGGED_PAGE_ATTENTION_V2", "ragged_page_attention_v2"),
    ("MULTI_LATENT_RAGGED_PAGE_ATTENTION_V1", "multi_latent_ragged_page_attention_v1"),
    ("REGRESSIVE_DECODE", "autoregressive_decodeattn autoregressive_decode"),
)
_ATTN_ENUM_BY_MECHANISM_KEY = {a: e for e, aliases in _ATTN_PAIRS for a in aliases.split()}
_TASK_KEY_AUTO_CLASS = {
    **{_slugify(k).replace("-", ""): v for k, v in _AUTO_CLASS_BY_TASK_DISPLAY.items()},
    "sequencetosequence": _AUTO_CLASS_BY_TASK_DISPLAY["Seq2SeqLM"],
}
_TASK_KEY_PIPELINE_TAG = {
    **{_slugify(k).replace("-", ""): v for k, v in _PIPELINE_TAG_BY_TASK_DISPLAY.items()},
    "sequencetosequence": _PIPELINE_TAG_BY_TASK_DISPLAY["Seq2SeqLM"],
}

_UNIFIED_README_TEMPLATE = """\
{%- if __IS_TRAINER__ -%}
{%- set tk = (model.model_task_str | string | lower | replace('-', '') | replace('_', '')) -%}
{%- set auto_class, pipeline_tag = __AUTO_CLASS_MAP__.get(tk, "AutoEasyDeLModelForCausalLM"), __PIPELINE_TAG_MAP__.get(tk) -%}
{%- set attn_enum = __ATTN_ENUM_MAP__.get((model.attn_mechanism_str | string | lower), "AUTO") -%}
{%- set dl, pdl = (model.dtype_str | string | lower), (model.param_dtype_str | string | lower) -%}
{%- set jnp_dtype = 'bfloat16' if 'bfloat16' in dl else ('float32' if 'float32' in dl else ('float64' if 'float64' in dl else 'float16')) -%}
{%- set jnp_param_dtype = 'bfloat16' if 'bfloat16' in pdl else ('float32' if 'float32' in pdl else ('float64' if 'float64' in pdl else 'float16')) -%}
{%- else -%}
{%- set model_type, task, pipeline_tag, auto_class, attn_enum = model.model_type_for_display, model.task_display, model.pipeline_tag, model.auto_class, model.attn_enum -%}
{%- endif -%}
---
library_name: easydel
{% if pipeline_tag %}pipeline_tag: {{ pipeline_tag }}
{% endif %}tags:
  - easydel
  - jax
{% if __IS_TRAINER__ %}  - training
  - "{{ model.architecture }}"
  - "{{ model.model_task_str }}"
  - "{{ model.attn_mechanism_str }}"
{% if model.device_info.platform != "UNKNOWN" %}  - "{{ model.device_info.platform }}"
{% endif %}{% else %}  - "{{ model_type }}"
  - "{{ task }}"
  - "{{ model.attn_mechanism }}"
{% endif %}---

<p align="center"><a href="https://github.com/erfanzar/EasyDeL"><img src="https://raw.githubusercontent.com/erfanzar/easydel/main/images/easydel-logo-with-text.png" height="80" alt="EasyDeL" /></a></p>
{% if __IS_TRAINER__ -%}
<h1 align="center">Training Run: {{ model.name }}</h1>
<p align="center"><a href="https://github.com/erfanzar/EasyDeL"><img src="https://img.shields.io/static/v1?label=EasyDeL&message=v{{ easydel_version }}&color=blue&style=flat-square" alt="EasyDeL" /></a> <img src="https://img.shields.io/static/v1?label=Arch&message={{ model.architecture | urlencode }}&color=0A66C2&style=flat-square" alt="Arch" /> <img src="https://img.shields.io/static/v1?label=Task&message={{ model.model_task_str | urlencode }}&color=green&style=flat-square" alt="Task" /> <img src="https://img.shields.io/static/v1?label=Attention&message={{ model.attn_mechanism_str | urlencode }}&color=8A2BE2&style=flat-square" alt="Attention" /></p>

## Run Summary
| Key | Value |
| --- | --- |
| Model / Arch / Task | `{{ model.name }}` / `{{ model.architecture }}` / `{{ model.model_task_str }}` |
| Attention | `{{ model.attn_mechanism_str }}` (`AttentionMechanisms.{{ attn_enum }}`) |
| Platform / Devices (total/local) | `{{ model.device_info.platform }}` / `{{ model.device_info.device_count }}` (`{{ model.device_info.host_device_count }}`) |
| Dtype / Param / EasyDeL | `{{ model.dtype_str }}` / `{{ model.param_dtype_str }}` / `v{{ easydel_version }}` |
{% else -%}
<h1 align="center">{{ model.name }}</h1>
<div align="center">{{ model.description or "A model compatible with the EasyDeL JAX stack." }}</div>

## Overview
{{ model.overview or "Loaded with EasyDeL on JAX (CPU/GPU/TPU) using `auto_shard_model=True` and configurable `dtype`/`param_dtype`/`precision`." }}
{% endif %}

## {{ "Load This Checkpoint" if __IS_TRAINER__ else "Quickstart" }}
```python
import easydel as ed
from jax import numpy as jnp, lax

{% if __IS_TRAINER__ -%}
repo_id, dtype, param_dtype = "user/model-id", jnp.{{ jnp_dtype }}, jnp.{{ jnp_param_dtype }}
{% else -%}
repo_id, dtype, param_dtype = "{{ model.repo_id }}", jnp.bfloat16, jnp.bfloat16
{% endif -%}
model = ed.{{ auto_class }}.from_pretrained(
    repo_id, dtype=dtype, param_dtype=param_dtype, precision=lax.Precision("fastest"),
{% if not __IS_TRAINER__ %}    sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"), sharding_axis_dims=(1, 1, -1, 1, 1, 1),
{% endif %}    config_kwargs=ed.EasyDeLBaseConfigDict(attn_dtype=dtype, attn_mechanism=ed.AttentionMechanisms.{{ attn_enum }}{% if not __IS_TRAINER__ %}, fsdp_is_ep_bound=True, sp_is_ep_bound=True, moe_method=ed.MoEMethods.FUSED_MOE{% endif %}),
    auto_shard_model=True{% if not __IS_TRAINER__ %}, partition_axis=ed.PartitionAxis(){% endif %},
)
```
{% if not __IS_TRAINER__ %}Pass `from_torch=True` to `from_pretrained(...)` if the repository only provides PyTorch weights.
{% endif %}
## Sharding & Parallelism
EasyDeL shards across a 6D logical mesh `("pp","dp","fsdp","ep","tp","sp")` (`-1` infers the remaining axis):
```text
8 devices: (1, 1, 8, 1, 1, 1)  # pure FSDP
8 devices: (1, 2, 4, 1, 1, 1)  # 2-way DP x 4-way FSDP
8 devices: (1, 1, 4, 1, 2, 1)  # 4-way FSDP x 2-way TP
```

## Using via `eLargeModel` (ELM)
```python
from easydel import eLargeModel
elm = eLargeModel.from_pretrained({% if __IS_TRAINER__ %}repo_id{% else %}"{{ model.repo_id }}"{% endif %})
elm.set_dtype("bf16")
elm.set_sharding(axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"), axis_dims=(1, 1, -1, 1, 1, 1))
model = elm.build_model()  # or elm.build_esurge()
```
{% if __IS_TRAINER__ %}
## Hyperparameters
| Key | Value |
| --- | --- |
| LR / Opt / Sched / Warmup / WD | `{{ arguments.learning_rate }}`{% if arguments.learning_rate_end is not none and arguments.learning_rate_end != arguments.learning_rate %} -> `{{ arguments.learning_rate_end }}`{% endif %} / `{{ arguments.optimizer }}` / `{{ arguments.scheduler }}` / `{{ arguments.warmup_steps }}` / `{{ arguments.weight_decay }}` |
| Loss config | `{{ arguments.loss_config | string }}` |
| Epochs / Batch / Max len / Grad accum | `{{ arguments.num_train_epochs }}` / `{{ arguments.total_batch_size }}` / `{{ arguments.max_length }}` / `{{ arguments.gradient_accumulation_steps }}` |
| Checkpointing / Max steps / Eval / Time | `{{ config.gradient_checkpointing }}` / `{{ arguments.max_training_steps if arguments.max_training_steps is not none else "Not Set" }}` / `{{ arguments.max_evaluation_steps if arguments.max_evaluation_steps is not none else "Not Set" }}` / `{{ arguments.training_time_limit if arguments.training_time_limit is not none else "Not Set" }}` |
{% else %}
```yaml
model: { name_or_path: "{{ model.repo_id }}" }
loader: { dtype: bf16, param_dtype: bf16 }
sharding: { axis_dims: [1, 1, -1, 1, 1, 1], auto_shard_model: true }
```
## Features, Tasks & License
{% if model.features %}**Model-specific:** {{ model.features | join('; ') }}
{% endif %}**Tasks:** {% if model.supported_tasks %}{{ model.supported_tasks | join(', ') }}{% else %}{{ task }}{% endif %} | **Install:** `pip install easydel` ([GitHub](https://github.com/erfanzar/EasyDeL) | [Docs](https://easydel.readthedocs.io/en/latest/)).
{% if model.limitations %}{% for l in model.limitations %}- {{ l }}
{% endfor %}{% else %}- Refer to the original model card for training data, evaluation, and intended use.
{% endif %}- EasyDeL is Apache-2.0; model weights follow the original repository's license.
{% endif %}
## Citation
```bibtex
@misc{Zare Chavoshi_2023, title={EasyDeL: An open-source library for enhancing and streamlining the training process of machine learning models}, url={https://github.com/erfanzar/EasyDeL}, author={Zare Chavoshi, Erfan}, year={2023}}
```
{% if __IS_TRAINER__ %}---
Generated by EasyDeL v{{ easydel_version }}.
{% endif %}"""


def _build_template(*, trainer: bool) -> str:
    return (
        _UNIFIED_README_TEMPLATE.replace("__IS_TRAINER__", "true" if trainer else "false")
        .replace("__AUTO_CLASS_MAP__", repr(_TASK_KEY_AUTO_CLASS))
        .replace("__PIPELINE_TAG_MAP__", repr(_TASK_KEY_PIPELINE_TAG))
        .replace("__ATTN_ENUM_MAP__", repr(_ATTN_ENUM_BY_MECHANISM_KEY))
    )


EASYDEL_TRAINER_README_TEMPLATE = _build_template(trainer=True)
JINJA_TEMPLATE = _build_template(trainer=False)


@dataclass
class ModelInfo:
    """Payload consumed by :class:`ReadmeGenerator` Jinja templates."""

    name: str
    type: str
    repo_id: str
    description: str | None = None
    model_type: str | None = None
    model_task: str = "CausalLM"
    attn_mechanism: str = "vanilla"
    features: list[str] | None = None
    supported_tasks: list[str] | None = None
    limitations: list[str] | None = None
    version: str = field(default_factory=_get_default_easydel_version)
    overview: str | None = None

    def __post_init__(self):
        for attr in ("model_type", "model_task", "attn_mechanism"):
            if hasattr(value := getattr(self, attr, None), "value"):
                setattr(self, attr, value.value)

    @property
    def model_type_for_display(self) -> str:
        return self.model_type or self.type

    @property
    def task_display(self) -> str:
        raw = str(self.model_task or "").strip() or "CausalLM"
        return _TASK_DISPLAY_BY_SLUG.get(_slugify(raw), raw)

    @property
    def pipeline_tag(self) -> str | None:
        return _PIPELINE_TAG_BY_TASK_DISPLAY.get(self.task_display)

    @property
    def auto_class(self) -> str:
        return _AUTO_CLASS_BY_TASK_DISPLAY.get(self.task_display, "AutoEasyDeLModel")

    @property
    def attn_enum(self) -> str:
        return _ATTN_ENUM_BY_MECHANISM_KEY.get(_normalize_identifier(self.attn_mechanism or "auto"), "AUTO")

    @property
    def repo_is_local(self) -> bool:
        if not (rid := str(self.repo_id or "")):
            return False
        if rid.startswith(("/", "./", "../")) or re.match(r"^[A-Za-z]:\\\\", rid):
            return True
        with contextlib.suppress(Exception):
            return Path(rid).exists()
        return False

    @property
    def repo_badge_message(self) -> str:
        rid = str(self.repo_id or "")
        if self.repo_is_local:
            with contextlib.suppress(Exception):
                return Path(rid).name or rid
        return rid


class ReadmeGenerator:
    """Render a HuggingFace-style README from a :class:`ModelInfo` payload."""

    def __init__(self, template_dir: str | None = None, *, template_name: str | None = None):
        self.template_name = template_name
        paths = ([template_dir] if template_dir and os.path.exists(template_dir) else []) + [os.path.dirname(__file__)]
        self.env = Environment(
            loader=FileSystemLoader(paths),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        self.env.filters.setdefault("urlencode", lambda value: quote(str(value), safe=""))
        self._compiled_template = None

    def _get_template(self):
        if self._compiled_template is None:
            for name in ([self.template_name] if self.template_name else []) + [DEFAULT_MODEL_CARD_TEMPLATE_NAME]:
                with contextlib.suppress(TemplateNotFound):
                    self._compiled_template = self.env.get_template(name)
                    return self._compiled_template
            self._compiled_template = self.env.from_string(JINJA_TEMPLATE)
        return self._compiled_template

    def generate_readme(self, model_info: ModelInfo, output_path: str | None = None) -> str:
        """Render the README template for ``model_info`` and optionally write it to ``output_path``."""
        try:
            content = _collapse_extra_blank_lines(self._get_template().render(model=model_info)).strip() + "\n"
            if output_path:
                out = ePath(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(content)
                logger.info(f"README saved to {out}")
            return content
        except Exception:
            logger.exception("Error generating README for %s", model_info.name)
            raise
