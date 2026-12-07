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

"""Pure-Python AST guardrails for eSurge serving & modular cache contracts.

These checks run on CPU in CI without importing JAX or executing array compute.
They enforce five repository-wide contracts across ``easydel/modules/``:

1. Every ``*ForCausalLM`` class is decorated with ``@register_module(...)`` so
   ``AutoEasyDeLModelForCausalLM`` and eLarge always resolve it.
2. Every registered ``CAUSAL_LM`` / ``IMAGE_TEXT_TO_TEXT`` / ``ANY_TO_ANY`` head
   (minus a tiny documented allowlist) accepts eSurge's serving kwargs
   (``past_key_values``, ``cache_metadata``, ``position_ids``, ``apply_lm_head``)
   in ``forward(...)``.
3. Every override of ``create_ragged_page_cache_config`` or
   ``create_unified_attention_cache_config`` accepts the full keyword surface
   passed by ``eSurge`` (``model_runner.py``) and ``EasyGenerationMixin``.
4. No ``for ... in range(width)`` + ``jnp.stack`` Python-unrolled convolution
   loops in ``easydel/modules/`` (which blow up compile time and HBM on large
   serving buckets; use ``ragged_causal_conv1d`` instead).
5. No model-local ``BaseCache`` subclasses outside ``easydel/caching/``
   (allowlist is empty), and ``inkling2`` does not define or require bespoke
   ``ConvKVCache`` in ``init_cache``.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_ok

_EASYDEL_ROOT = Path(__file__).resolve().parents[3] / "easydel"
_MODULES_ROOT = _EASYDEL_ROOT / "modules"
_INKLING2_MODELING_PATH = _MODULES_ROOT / "inkling2" / "modeling_inkling2.py"

_ESURGE_SERVING_TASKS = frozenset(
    {
        "TaskType.CAUSAL_LM",
        "TaskType.IMAGE_TEXT_TO_TEXT",
        "TaskType.ANY_TO_ANY",
    }
)

# Rule 2 allowlist: (rel_path, class_name) -> justification.
# Note: WhisperForConditionalGeneration is registered under SPEECH_SEQUENCE_TO_SEQUENCE
# (served by vWhisper) and Qwen3OmniMoeTalker* are unregistered audio-codec helpers, so
# neither enters the CAUSAL_LM / IMAGE_TEXT_TO_TEXT / ANY_TO_ANY filter below.
_SERVING_KWARGS_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "modules/gemma4_assistant/modeling_gemma4_assistant.py",
        "Gemma4AssistantForCausalLM",
    ): "Speculative drafter head (return_dense_logits=False, not served standalone by eSurge).",
    (
        "modules/rwkv/modeling_rwkv.py",
        "RwkvForCausalLM",
    ): "Legacy raw-state RWKV (state: list[Array], pending HybridCache/RecurrentCacheView migration).",
}

# Rule 3 required keyword surfaces matching model_runner.py and generation.py.
_RAGGED_PAGE_CACHE_CONFIG_KWARGS = frozenset(
    {
        "max_length",
        "page_size",
        "hbm_utilization",
        "dtype",
        "max_cache_tokens",
        "reserved_bytes_per_device",
    }
)
_STANDARD_RAGGED_PAGE_CACHE_CONFIG_KWARGS = frozenset(
    {
        "max_length",
        "page_size",
        "hbm_utilization",
        "dtype",
        "num_hidden_layers_override",
        "max_cache_tokens",
        "reserved_bytes_per_device",
    }
)
_UNIFIED_ATTENTION_CACHE_CONFIG_KWARGS = frozenset(
    {
        "max_length",
        "page_size",
        "hbm_utilization",
        "dtype",
        "max_cache_tokens",
        "layer_indices",
        "num_hidden_layers_override",
        "reserved_bytes_per_device",
    }
)

# Rule 4 patterns for width/sequence-unrolled conv stacks.
_STACK_NAMES = frozenset({"jnp.stack", "stack"})
_UNROLLED_WIDTH_TOKENS = ("width", "seq_len", "num_tokens", "max_len", "chunk_len", "token")

# Rule 5 allowlist: (rel_path, class_name) -> justification.
# ZERO model-local BaseCache subclasses may exist outside easydel/caching/.
_BESPOKE_CACHE_ALLOWLIST: dict[tuple[str, str], str] = {}

_BESPOKE_INKLING2_CACHE_NAMES = frozenset({"ConvKVCache", "ConvKVCacheConfig", "Inkling2Cache", "Inkling2CacheConfig"})


def _qualified_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _qualified_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


@functools.cache
def _parse_file(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _iter_module_sources() -> list[Path]:
    return sorted(_MODULES_ROOT.rglob("*.py"))


def _base_class_names(cls: ast.ClassDef) -> list[str]:
    names: list[str] = []
    for base in cls.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            names.append(target.attr)
    return names


def _registered_task_types(cls: ast.ClassDef) -> list[str]:
    tasks: list[str] = []
    for dec in cls.decorator_list:
        if isinstance(dec, ast.Call) and _qualified_name(dec.func).endswith("register_module"):
            task_arg = dec.args[0] if dec.args else None
            if task_arg is None:
                for kw in dec.keywords:
                    if kw.arg == "task_type":
                        task_arg = kw.value
                        break
            tasks.append(_qualified_name(task_arg) if task_arg is not None else "<unknown>")
    return tasks


def _delegates_kwargs_to_super_forward(fn: ast.FunctionDef) -> bool:
    """Return True when ``fn`` accepts ``**kwargs`` and forwards it through ``super().forward``."""
    if fn.args.kwarg is None:
        return False
    kw_name = fn.args.kwarg.arg
    uses_super_forward = False
    forwards_varkw = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and node.attr == "forward":
            if isinstance(node.value, ast.Call) and _qualified_name(node.value.func) == "super":
                uses_super_forward = True
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id == kw_name:
                    forwards_varkw = True
    return uses_super_forward and forwards_varkw


@functools.cache
def _build_class_index() -> dict[str, list[tuple[str, int, list[str], list[str], dict[str, ast.FunctionDef]]]]:
    index: dict[str, list[tuple[str, int, list[str], list[str], dict[str, ast.FunctionDef]]]] = {}
    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        if rel.startswith("modules/auto/"):
            continue
        tree = _parse_file(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            methods = {stmt.name: stmt for stmt in node.body if isinstance(stmt, ast.FunctionDef)}
            index.setdefault(node.name, []).append(
                (rel, node.lineno, _base_class_names(node), _registered_task_types(node), methods)
            )
    return index


def test_every_causal_lm_is_registered() -> None:
    """Every ``*ForCausalLM`` class in ``easydel/modules/`` must carry ``@register_module(...)``."""
    class_index = _build_class_index()
    offenders: list[str] = []

    for cls_name in sorted(class_index):
        if not cls_name.endswith("ForCausalLM"):
            continue
        for rel, lineno, _bases, tasks, _methods in class_index[cls_name]:
            if not tasks:
                offenders.append(f"{rel}:{lineno} ({cls_name}): missing @register_module(...) decorator")

    assert not offenders, (
        "Unregistered `*ForCausalLM` class(es) found in easydel/modules/.\n"
        "Decorate every CausalLM head with `@register_module(TaskType.CAUSAL_LM, ...)` "
        "so AutoEasyDeLModelForCausalLM and eLarge can resolve it:\n" + "\n".join(f"  - {item}" for item in offenders)
    )


def test_esurge_causal_heads_accept_serving_kwargs() -> None:
    """Registered serving heads must accept ``past_key_values``, ``cache_metadata``, ``position_ids``, ``apply_lm_head``."""
    class_index = _build_class_index()

    def resolve_forward_signature(
        cls_name: str,
        seen: set[str] | None = None,
    ) -> tuple[set[str], bool, str, int] | None:
        seen = set() if seen is None else seen
        if cls_name in seen:
            return None
        seen.add(cls_name)
        for rel, _lineno, bases, _tasks, methods in class_index.get(cls_name, ()):
            if "forward" in methods:
                fn = methods["forward"]
                explicit = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
                has_varkw = fn.args.kwarg is not None
                if _delegates_kwargs_to_super_forward(fn):
                    for base in bases:
                        inherited = resolve_forward_signature(base, set(seen))
                        if inherited is not None:
                            explicit |= inherited[0]
                            has_varkw = has_varkw or inherited[1]
                            break
                return explicit, has_varkw, rel, fn.lineno
            for base in bases:
                inherited = resolve_forward_signature(base, seen)
                if inherited is not None:
                    return inherited
        return None

    offenders: list[str] = []
    for cls_name in sorted(class_index):
        for rel, lineno, _bases, tasks, _methods in class_index[cls_name]:
            if not any(task in _ESURGE_SERVING_TASKS for task in tasks):
                continue
            if (rel, cls_name) in _SERVING_KWARGS_ALLOWLIST:
                continue
            resolved = resolve_forward_signature(cls_name)
            if resolved is None:
                offenders.append(f"{rel}:{lineno} ({cls_name}): could not resolve forward(...) in modules/")
                continue
            explicit_args, has_varkw, fwd_rel, fwd_line = resolved
            missing = [k for k in ("past_key_values", "cache_metadata", "apply_lm_head") if k not in explicit_args]
            if "position_ids" not in explicit_args and not has_varkw:
                missing.append("position_ids")
            if missing:
                offenders.append(
                    f"{rel}:{lineno} ({cls_name}, forward@{fwd_rel}:{fwd_line}): missing serving kwargs {missing}"
                )

    assert not offenders, (
        "Registered eSurge serving head(s) missing required forward() kwargs:\n"
        "Every CAUSAL_LM / IMAGE_TEXT_TO_TEXT / ANY_TO_ANY head must accept "
        "`past_key_values`, `cache_metadata`, `position_ids`, and `apply_lm_head`:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_esurge_cache_config_overrides_accept_runner_kwargs() -> None:
    """Model overrides of eSurge cache-config builders must accept all kwargs passed by ``model_runner.py``."""
    offenders: list[str] = []

    required_by_method = {
        "create_ragged_page_cache_config": _RAGGED_PAGE_CACHE_CONFIG_KWARGS,
        "_create_standard_ragged_page_cache_config": _STANDARD_RAGGED_PAGE_CACHE_CONFIG_KWARGS,
        "create_unified_attention_cache_config": _UNIFIED_ATTENTION_CACHE_CONFIG_KWARGS,
    }

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for stmt in node.body:
                if not isinstance(stmt, ast.FunctionDef) or stmt.name not in required_by_method:
                    continue
                if stmt.args.kwarg is not None:
                    continue
                accepted = {arg.arg for arg in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)}
                missing = sorted(required_by_method[stmt.name] - accepted)
                if missing:
                    offenders.append(f"{rel}:{stmt.lineno} ({node.name}.{stmt.name}): missing kwargs {missing}")

    assert not offenders, (
        "Model cache-config override(s) reject kwargs passed by eSurge model_runner.py / EasyGenerationMixin:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_no_python_width_loop_conv_stack_in_modules() -> None:
    """Reject ``for ... in range(width)`` + ``jnp.stack`` conv unrolls in ``easydel/modules/``."""
    offenders: list[str] = []

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(path)
        for node in ast.walk(tree):
            # Pattern A: jnp.stack([conv_window[...] for i in range(width)], ...)
            if isinstance(node, ast.Call) and _qualified_name(node.func) in _STACK_NAMES:
                if node.args and isinstance(node.args[0], (ast.ListComp, ast.GeneratorExp)):
                    comp = node.args[0]
                    for gen in comp.generators:
                        if isinstance(gen.iter, ast.Call) and _qualified_name(gen.iter.func) == "range":
                            iter_src = ast.unparse(gen.iter).lower()
                            elt_src = ast.unparse(comp.elt).lower()
                            if "conv" in elt_src or any(tok in iter_src for tok in _UNROLLED_WIDTH_TOKENS):
                                offenders.append(f"{rel}:{node.lineno}: {ast.unparse(node)}")
            # Pattern B: imperative `for i in range(width): buf.append(...)` + `jnp.stack(buf, ...)`
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stacked_names: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and _qualified_name(sub.func) in _STACK_NAMES:
                        if sub.args and isinstance(sub.args[0], ast.Name):
                            stacked_names.add(sub.args[0].id)
                if not stacked_names:
                    continue
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.For):
                        continue
                    if not (isinstance(sub.iter, ast.Call) and _qualified_name(sub.iter.func) == "range"):
                        continue
                    iter_src = ast.unparse(sub.iter).lower()
                    if not any(tok in iter_src for tok in _UNROLLED_WIDTH_TOKENS):
                        continue
                    for inner in ast.walk(sub):
                        if (
                            isinstance(inner, ast.Call)
                            and isinstance(inner.func, ast.Attribute)
                            and inner.func.attr == "append"
                            and isinstance(inner.func.value, ast.Name)
                            and inner.func.value.id in stacked_names
                        ):
                            offenders.append(
                                f"{rel}:{sub.lineno} ({node.name}): "
                                f"width-unrolled `for ... in {ast.unparse(sub.iter)}` appended to "
                                f"`{inner.func.value.id}` and stacked with jnp.stack"
                            )
                            break

    assert not offenders, (
        "Python width-unrolled `for ... in range(width)` + `jnp.stack` conv loop(s) found in easydel/modules/.\n"
        "Use `OperationRegistry.create('ragged_causal_conv1d', ...)` to avoid O(width) compile/HBM OOM cliffs:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_no_new_bespoke_base_cache_subclasses_in_modules() -> None:
    """Ban model-local ``BaseCache`` subclasses outside ``easydel/caching/`` and bespoke ``ConvKVCache`` in ``inkling2``."""
    offenders: list[str] = []

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = _base_class_names(node)
            cache_bases = [b for b in bases if b.endswith("Cache") and not b.endswith("CacheMixin")]
            if cache_bases and (rel, node.name) not in _BESPOKE_CACHE_ALLOWLIST:
                offenders.append(
                    f"{rel}:{node.lineno} (class {node.name}({', '.join(bases)})): "
                    "bespoke BaseCache subclass outside easydel/caching/"
                )

    if _INKLING2_MODELING_PATH.is_file():
        rel = _INKLING2_MODELING_PATH.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(_INKLING2_MODELING_PATH)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "init_cache":
                referenced: list[str] = []
                if node.returns is not None:
                    ret_src = ast.unparse(node.returns)
                    if any(name in ret_src for name in _BESPOKE_INKLING2_CACHE_NAMES):
                        referenced.append(f"returns {ret_src}")
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in _BESPOKE_INKLING2_CACHE_NAMES:
                        referenced.append(f"references {sub.id} at L{sub.lineno}")
                if referenced:
                    offenders.append(
                        f"{rel}:{node.lineno} (init_cache): bespoke ConvKVCache still required ({', '.join(referenced)})"
                    )

    assert not offenders, (
        "Bespoke model-local BaseCache subclass or Inkling2 ConvKVCache init_cache found:\n"
        "Use shared `HybridCache` / `ParallelHybridCacheView` + `operation_cache.py` under easydel/caching/:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )
