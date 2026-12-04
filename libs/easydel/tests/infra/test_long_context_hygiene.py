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

"""Pure-Python AST guardrails preventing long-context OOM regressions in EasyDeL.

These checks run on CPU in CI without importing JAX or executing array compute.
They guard against recurring long-context (131K+) failure modes in model code
and loss helpers:

1. Hard-coding ``AttentionMechanisms.VANILLA`` / ``"vanilla"`` or clearing
   ``impl_decode = None`` inside ``easydel/modules/``.
2. Computing inline ``einsum`` / ``matmul`` + ``softmax`` attention inside
   attention classes in ``easydel/modules/`` instead of routing through
   ``FlexibleAttentionModule`` / ``OperationRegistry``.
3. Materializing dense ``O(L^2)`` triangular masks (``tril(ones(...))`` /
   ``triu(ones(...))``) or pairwise relative-distance matrices
   (``q_idx[..., :, None] - k_idx[..., None, :]``) inside model files.
4. Calling ``one_hot(..., num_experts)`` inside MoE auxiliary load-balancing
   loss or capacity-mask helpers (which blows up HBM at long context).
5. Overriding ``forward(...)`` on ``*ForCausalLM`` / ``*ForConditionalGeneration``
   heads without an explicit ``apply_lm_head`` parameter (hiding it behind
   ``**kwargs`` breaks chunked LM-head eligibility) or omitting ``loss_type``
   on ``*ForConditionalGeneration`` heads.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_ok

_EASYDEL_ROOT = Path(__file__).resolve().parents[2] / "easydel"
_MODULES_ROOT = _EASYDEL_ROOT / "modules"
_LOSS_UTILS_PATH = _EASYDEL_ROOT / "infra" / "loss_utils.py"
_MOE_MODULE_PATH = _EASYDEL_ROOT / "layers" / "moe" / "_moe_module.py"

# Rule 1 allowlist: (rel_path, enclosing_class_name) -> justification.
# ZERO text decoders and ZERO packed vision encoders may be listed here.
_VANILLA_ATTENTION_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "modules/gemma4_assistant/modeling_gemma4_assistant.py",
        "Gemma4AssistantQOnlyAttention",
    ): "Speculative drafter Q-only cross-attention over tiny draft q_len.",
}

# Rule 2 allowlist: (rel_path, class_name, method_name) -> justification.
# Only bounded O(S) pooling probes or bounded O(chunk * topk) sparse gathers.
_INLINE_SOFTMAX_ATTENTION_ALLOWLIST: dict[tuple[str, str, str], str] = {
    (
        "modules/siglip/modeling_siglip.py",
        "MultiheadAttention",
        "forward",
    ): "Fixed single-query (qss=1) learned-probe pooling head in SiglipMultiheadAttentionPoolingHead (O(S)).",
    (
        "modules/qwen4_exp/modeling_qwen4_exp.py",
        "Qwen4ExpAttention",
        "_paged_gather_attention",
    ): "Bounded sparse top-k gather attention over chunk=64 queries and width=topk keys (O(chunk * topk)).",
    (
        "modules/qwen4_exp/modeling_qwen4_exp.py",
        "Qwen4ExpAttention",
        "_decode_gather_attention",
    ): "Single-token decode (q_len=1) sparse top-k gather attention over width=topk keys (O(topk)).",
}

# Rule 3 allowlist: (rel_path, class_name, method_name) -> justification.
_PAIRWISE_DISTANCE_ALLOWLIST: dict[tuple[str, str, str], str] = {
    (
        "modules/deepseek_v4/modeling_deepseek_v4.py",
        "DeepseekV4Attention",
        "_decode_attend",
    ): "Single-token decode [B, W] sliding-window ring-slot offset arithmetic (not [L, L]).",
}

# Rule 5 allowlists: (rel_path, class_name) -> justification.
# Only non-standard drafter or audio-codec heads that do not use a text lm_head.
_APPLY_LM_HEAD_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "modules/gemma4_assistant/modeling_gemma4_assistant.py",
        "Gemma4AssistantForCausalLM",
    ): "Speculative drafter wrapper using a centroid masked_embedding head (return_dense_logits=False by default).",
    (
        "modules/qwen3_omni_moe/modeling_qwen3_omni_moe.py",
        "Qwen3OmniMoeTalkerForConditionalGeneration",
    ): "Audio codec talker using apply_codec_head rather than text lm_head.",
    (
        "modules/qwen3_omni_moe/modeling_qwen3_omni_moe.py",
        "Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration",
    ): "Multi-codebook audio RVQ predictor using per-codebook codec heads rather than text lm_head.",
}

_LOSS_TYPE_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "modules/qwen3_omni_moe/modeling_qwen3_omni_moe.py",
        "Qwen3OmniMoeTalkerForConditionalGeneration",
    ): "Audio codec talker head (not standard text CausalLM loss).",
    (
        "modules/qwen3_omni_moe/modeling_qwen3_omni_moe.py",
        "Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration",
    ): "Multi-codebook audio RVQ predictor head (not standard text CausalLM loss).",
}

_SOFTMAX_NAMES = frozenset({"jax.nn.softmax", "nn.softmax", "softmax"})
_MATMUL_NAMES = frozenset(
    {
        "jnp.einsum",
        "einsum",
        "jnp.matmul",
        "matmul",
        "jax.lax.dot_general",
        "lax.dot_general",
    }
)
_TRIANGULAR_NAMES = frozenset({"jnp.tril", "tril", "np.tril", "jnp.triu", "triu", "np.triu"})
_DENSE_FILL_NAMES = frozenset(
    {
        "jnp.ones",
        "ones",
        "np.ones",
        "jnp.full",
        "full",
        "np.full",
        "jnp.zeros",
        "zeros",
        "np.zeros",
        "jnp.broadcast_to",
        "broadcast_to",
        "np.broadcast_to",
    }
)
_ONE_HOT_NAMES = frozenset({"jax.nn.one_hot", "nn.one_hot", "one_hot"})
_MOE_ONE_HOT_FUNC_TOKENS = ("aux_loss", "load_balancing", "capacity")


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


def _iter_modeling_sources() -> list[Path]:
    return sorted(
        path for path in _MODULES_ROOT.rglob("*.py") if path.name.startswith("modeling_") or path.name == "_drafting.py"
    )


def _is_vanilla_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value == "vanilla":
        return True
    qname = _qualified_name(node)
    if qname.endswith("AttentionMechanisms.VANILLA") or qname.endswith("AttentionMechanisms.VANILLA.value"):
        return True
    return False


def _is_none_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_full_slice(node: ast.AST) -> bool:
    return isinstance(node, ast.Slice) and node.lower is None and node.upper is None and node.step is None


def _pairwise_axis_kind(node: ast.AST) -> str | None:
    """Return ``'col'`` for ``[..., :, None]`` or ``'row'`` for ``[..., None, :]``."""
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Tuple) and len(sl.elts) >= 2:
            penultimate, last = sl.elts[-2], sl.elts[-1]
            if _is_full_slice(penultimate) and _is_none_constant(last):
                return "col"
            if _is_none_constant(penultimate) and _is_full_slice(last):
                return "row"
    if isinstance(node, ast.Call) and _qualified_name(node.func) in (
        "jnp.expand_dims",
        "expand_dims",
        "np.expand_dims",
    ):
        axis_node = node.args[1] if len(node.args) >= 2 else None
        if axis_node is None:
            for kw in node.keywords:
                if kw.arg == "axis":
                    axis_node = kw.value
                    break
        if isinstance(axis_node, ast.UnaryOp) and isinstance(axis_node.op, ast.USub):
            if isinstance(axis_node.operand, ast.Constant):
                if axis_node.operand.value == 1:
                    return "col"
                if axis_node.operand.value == 2:
                    return "row"
    return None


def _iter_method_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    """Yield AST nodes inside ``fn`` (including helper closures, excluding nested classes)."""
    stack: list[ast.AST] = list(fn.body)
    while stack:
        current = stack.pop()
        if isinstance(current, ast.ClassDef):
            continue
        yield current
        stack.extend(ast.iter_child_nodes(current))


def _base_class_names(cls: ast.ClassDef) -> list[str]:
    names: list[str] = []
    for base in cls.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            names.append(target.attr)
    return names


def _class_attr_assignment(cls: ast.ClassDef, attr_name: str) -> tuple[bool, ast.AST | None]:
    """Return ``(found, value_node)`` for a class-body assignment to ``attr_name``."""
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == attr_name:
                    return True, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == attr_name and stmt.value is not None:
                return True, stmt.value
    return False, None


def test_no_hardcoded_vanilla_attention_in_modules() -> None:
    """Reject hard-coded VANILLA attention or ``impl_decode = None`` in ``easydel/modules/``."""
    offenders: list[str] = []

    def visit(node: ast.AST, rel: str, cls_name: str) -> None:
        if isinstance(node, ast.ClassDef):
            cls_name = node.name

        allowed = (rel, cls_name) in _VANILLA_ATTENTION_ALLOWLIST

        if not allowed:
            if isinstance(node, ast.Call):
                func_name = _qualified_name(node.func)
                for kw in node.keywords:
                    if kw.arg in ("attn_mechanism", "decode_attn_mechanism") and _is_vanilla_expr(kw.value):
                        offenders.append(
                            f"{rel}:{node.lineno} ({cls_name or '<module>'}): {func_name}({kw.arg}=VANILLA)"
                        )
                if func_name.endswith("OperationRegistry.create"):
                    first_arg = node.args[0] if node.args else None
                    if first_arg is None:
                        for kw in node.keywords:
                            if kw.arg in ("name", "impl_name"):
                                first_arg = kw.value
                                break
                    if first_arg is not None and _is_vanilla_expr(first_arg):
                        offenders.append(f"{rel}:{node.lineno} ({cls_name or '<module>'}): {ast.unparse(node)}")
                if func_name == "setattr" and len(node.args) >= 3:
                    attr_arg, val_arg = node.args[1], node.args[2]
                    if isinstance(attr_arg, ast.Constant):
                        if attr_arg.value in ("attn_mechanism", "decode_attn_mechanism") and _is_vanilla_expr(val_arg):
                            offenders.append(f"{rel}:{node.lineno} ({cls_name or '<module>'}): {ast.unparse(node)}")
                        if attr_arg.value == "impl_decode" and _is_none_constant(val_arg):
                            offenders.append(f"{rel}:{node.lineno} ({cls_name or '<module>'}): {ast.unparse(node)}")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute):
                        if target.attr in ("attn_mechanism", "decode_attn_mechanism") and _is_vanilla_expr(node.value):
                            offenders.append(
                                f"{rel}:{node.lineno} ({cls_name or '<module>'}): "
                                f"{ast.unparse(target)} = {ast.unparse(node.value)}"
                            )
                        if target.attr == "impl_decode" and _is_none_constant(node.value):
                            offenders.append(
                                f"{rel}:{node.lineno} ({cls_name or '<module>'}): {ast.unparse(target)} = None"
                            )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute) and node.value is not None:
                if node.target.attr in ("attn_mechanism", "decode_attn_mechanism") and _is_vanilla_expr(node.value):
                    offenders.append(
                        f"{rel}:{node.lineno} ({cls_name or '<module>'}): "
                        f"{ast.unparse(node.target)} = {ast.unparse(node.value)}"
                    )
                if node.target.attr == "impl_decode" and _is_none_constant(node.value):
                    offenders.append(
                        f"{rel}:{node.lineno} ({cls_name or '<module>'}): {ast.unparse(node.target)} = None"
                    )

        for child in ast.iter_child_nodes(node):
            visit(child, rel, cls_name)

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        visit(_parse_file(path), rel, "")

    assert not offenders, (
        "Hard-coded VANILLA attention or `impl_decode = None` found in easydel/modules/.\n"
        "Honor `config.attn_mechanism` via FlexibleAttentionModule / OperationRegistry "
        "(or add a tiled kernel in libs/ejkernel/ + OperationImpl per Golden Rule #7):\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_no_inline_softmax_attention_in_modules() -> None:
    """Reject inline ``einsum``/``matmul`` + ``softmax`` inside attention classes in ``easydel/modules/``."""
    offenders: list[str] = []

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if "Attention" not in node.name or "AttentionResidual" in node.name:
                continue
            for stmt in node.body:
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if (rel, node.name, stmt.name) in _INLINE_SOFTMAX_ATTENTION_ALLOWLIST:
                    continue
                softmax_lines: list[int] = []
                matmul_lines: list[int] = []
                for sub in _iter_method_nodes(stmt):
                    if isinstance(sub, ast.Call):
                        qname = _qualified_name(sub.func)
                        if qname in _SOFTMAX_NAMES:
                            softmax_lines.append(sub.lineno)
                        elif qname in _MATMUL_NAMES:
                            matmul_lines.append(sub.lineno)
                    elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                        matmul_lines.append(sub.lineno)
                if softmax_lines and matmul_lines:
                    offenders.append(
                        f"{rel}:{stmt.lineno} ({node.name}.{stmt.name}): "
                        f"inline matmul/einsum (L{min(matmul_lines)}) + softmax (L{min(softmax_lines)})"
                    )

    assert not offenders, (
        "Inline manual Q@K^T + softmax attention found in easydel/modules/.\n"
        "Route attention through FlexibleAttentionModule / OperationRegistry instead:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_no_dense_quadratic_attention_tensors_in_modules() -> None:
    """Reject dense ``tril(ones(...))`` / ``[:, None] - [None, :]`` O(L^2) patterns in model files."""
    offenders: list[str] = []

    def visit(node: ast.AST, rel: str, cls_name: str, fn_name: str) -> None:
        if isinstance(node, ast.ClassDef):
            cls_name = node.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = node.name

        if isinstance(node, ast.Call) and _qualified_name(node.func) in _TRIANGULAR_NAMES:
            if (
                node.args
                and isinstance(node.args[0], ast.Call)
                and _qualified_name(node.args[0].func) in _DENSE_FILL_NAMES
            ):
                offenders.append(f"{rel}:{node.lineno} ({cls_name}.{fn_name}): {ast.unparse(node)}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            left_kind = _pairwise_axis_kind(node.left)
            right_kind = _pairwise_axis_kind(node.right)
            if {left_kind, right_kind} == {"col", "row"}:
                if (rel, cls_name, fn_name) not in _PAIRWISE_DISTANCE_ALLOWLIST:
                    offenders.append(f"{rel}:{node.lineno} ({cls_name}.{fn_name}): {ast.unparse(node)}")

        for child in ast.iter_child_nodes(node):
            visit(child, rel, cls_name, fn_name)

    for path in _iter_modeling_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        visit(_parse_file(path), rel, "<module>", "<module>")

    assert not offenders, (
        "Dense O(L^2) triangular mask or pairwise relative-distance tensor found in easydel/modules/.\n"
        "Pass lazy MaskInfo / sliding_window or implement a tiled O(BQ * BKV) kernel in libs/ejkernel/:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_no_one_hot_in_moe_aux_loss_or_capacity_mask() -> None:
    """Reject ``jax.nn.one_hot`` inside MoE aux-loss or capacity-mask helpers (O(B*L*K*E) HBM bomb)."""
    offenders: list[str] = []

    def scan_file(path: Path) -> None:
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        tree = _parse_file(path)

        def visit(node: ast.AST, scopes: tuple[str, ...]) -> None:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes = (*scopes, node.name)
            if isinstance(node, ast.Call) and _qualified_name(node.func) in _ONE_HOT_NAMES:
                lower_scopes = [s.lower() for s in scopes]
                if any(token in s for s in lower_scopes for token in _MOE_ONE_HOT_FUNC_TOKENS):
                    offenders.append(f"{rel}:{node.lineno} ({'.'.join(scopes)}): {ast.unparse(node)}")
            for child in ast.iter_child_nodes(node):
                visit(child, scopes)

        visit(tree, ())

    scan_file(_LOSS_UTILS_PATH)
    scan_file(_MOE_MODULE_PATH)
    for path in _iter_module_sources():
        scan_file(path)

    assert not offenders, (
        "`one_hot` found inside MoE load-balancing aux-loss or capacity-mask helper.\n"
        "Use O(E) `jax.ops.segment_sum` / argsort segmented rank instead of materializing [N, K, E]:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_causal_lm_and_vlm_chunked_forward_contracts() -> None:
    """Verify ``*ForCausalLM`` and ``*ForConditionalGeneration`` chunked-loss contracts.

    1. Any overridden ``forward(...)`` must explicitly declare ``apply_lm_head``
       in its parameter list (never hiding it behind ``**kwargs``).
    2. Every ``*ForConditionalGeneration`` head must declare ``loss_type``
       (directly or via a concrete superclass that assigns ``loss_type``), and
       no ``*ForCausalLM`` / ``*ForConditionalGeneration`` head may explicitly
       set ``loss_type = None``.
    """
    class_index: dict[str, list[tuple[str, int, list[str], bool, ast.AST | None, ast.FunctionDef | None]]] = {}

    for path in _iter_module_sources():
        rel = path.relative_to(_EASYDEL_ROOT).as_posix()
        if rel.startswith("modules/auto/"):
            continue
        tree = _parse_file(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            has_lt, lt_val = _class_attr_assignment(node, "loss_type")
            fwd = next(
                (stmt for stmt in node.body if isinstance(stmt, ast.FunctionDef) and stmt.name == "forward"),
                None,
            )
            class_index.setdefault(node.name, []).append(
                (rel, node.lineno, _base_class_names(node), has_lt, lt_val, fwd)
            )

    def resolves_explicit_loss_type(cls_name: str, seen: set[str] | None = None) -> bool:
        seen = set() if seen is None else seen
        if cls_name in seen:
            return False
        seen.add(cls_name)
        for _, _, bases, has_lt, lt_val, _ in class_index.get(cls_name, ()):
            if has_lt and not _is_none_constant(lt_val):
                return True
            if any(resolves_explicit_loss_type(base, seen) for base in bases):
                return True
        return False

    missing_apply_lm_head: list[str] = []
    missing_loss_type: list[str] = []

    for cls_name in sorted(class_index):
        if not (cls_name.endswith("ForCausalLM") or cls_name.endswith("ForConditionalGeneration")):
            continue
        for rel, lineno, _bases, has_lt, lt_val, fwd in class_index[cls_name]:
            if fwd is not None and (rel, cls_name) not in _APPLY_LM_HEAD_ALLOWLIST:
                explicit_args = [arg.arg for arg in (*fwd.args.posonlyargs, *fwd.args.args, *fwd.args.kwonlyargs)]
                if "apply_lm_head" not in explicit_args:
                    kw_suffix = f" (has **{fwd.args.kwarg.arg})" if fwd.args.kwarg else ""
                    missing_apply_lm_head.append(
                        f"{rel}:{fwd.lineno} ({cls_name}.forward): missing explicit `apply_lm_head` arg{kw_suffix}"
                    )

            if (rel, cls_name) not in _LOSS_TYPE_ALLOWLIST:
                if has_lt and _is_none_constant(lt_val):
                    missing_loss_type.append(f"{rel}:{lineno} ({cls_name}): explicitly sets `loss_type = None`")
                elif cls_name.endswith("ForConditionalGeneration") and not resolves_explicit_loss_type(cls_name):
                    missing_loss_type.append(
                        f"{rel}:{lineno} ({cls_name}): missing `loss_type` (ForConditionalGeneration is not in LOSS_MAPPING)"
                    )

    errors: list[str] = []
    if missing_apply_lm_head:
        errors.append(
            "Overridden CausalLM/VLM forward() missing explicit `apply_lm_head` parameter:\n"
            + "\n".join(f"  - {item}" for item in missing_apply_lm_head)
        )
    if missing_loss_type:
        errors.append(
            "CausalLM/VLM head missing required `loss_type` declaration:\n"
            + "\n".join(f"  - {item}" for item in missing_loss_type)
        )

    assert not errors, "\n\n".join(errors)
