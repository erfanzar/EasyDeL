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

"""Pure-Python math extraction, expression grading, and progress helpers for evaluations."""

from __future__ import annotations

import ast
import collections.abc
import fractions
import math
import operator
import re
import tempfile
import typing as tp
from pathlib import Path

if tp.TYPE_CHECKING:
    from .eval_tracker import EvalTracker

ProgressCallback = tp.Callable[[str, int, int, dict[str, float]], None]

_BOXED_RE = re.compile(r"\\boxed\{")
_EXACT_ANSWER_RE = re.compile(r"(?:exact\s+answer|final\s+answer|the\s+answer\s+is)\s*(?:is|:)\s*(.+)", re.IGNORECASE)
_GSM_HASH_RE = re.compile(r"####\s*([^\n]+)")
_STRICT_MATH_ANSWER_RE = re.compile(r"####\s*(-?[0-9\.\,]+)")
_NUMBER_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_LATEX_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}")
_NESTED_TEXT_WRAP_RE = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}")

_SAFE_BINOPS: dict[type[ast.operator], tp.Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], tp.Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS: dict[str, tp.Callable[[float], float]] = {"sqrt": math.sqrt, "abs": abs}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}
_STRIP_LATEX = (*r"\( \) \[ \] \left \right \, \! \; \: \quad \qquad".split(), "\\ ")
_LATEX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    *((tok, "") for tok in _STRIP_LATEX),
    *zip(("\\cdot", "\\times", "×", "−", "\\%"), ("*", "*", "*", "-", "%"), strict=True),
)


def _unwrap_regex(pattern: re.Pattern[str], text: str, limit: int = 4) -> str:
    for _ in range(limit):
        if (updated := pattern.sub(r"\1", text)) == text:
            break
        text = updated
    return text


def _extract_boxed_at(text: str, pos: int) -> str | None:
    depth, start = 1, pos
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def extract_all_boxed(text: str) -> list[str]:
    """Extract all balanced ``\\boxed{...}`` contents in appearance order."""
    return [b for m in _BOXED_RE.finditer(text) if (b := _extract_boxed_at(text, m.end())) is not None] if text else []


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the final balanced ``\\boxed{...}`` expression."""
    starts = [m.end() for m in _BOXED_RE.finditer(text)] if text else []
    return _extract_boxed_at(text, starts[-1]) if starts else None


def extract_math_int(text: str) -> int | None:
    """Extract the final integer answer from a math completion (e.g. AIME)."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    nums = re.findall(r"-?\d+", _THOUSANDS_RE.sub("", (boxed if boxed is not None else text[-300:]) or ""))
    try:
        return int(nums[-1]) if nums else None
    except ValueError:
        return None


def _extract_answer(text: str, *, include_hash: bool, prefer_number: bool) -> str | None:
    if not text:
        return None
    if (boxed := extract_last_boxed(text)) and boxed.strip():
        return boxed.strip()
    if include_hash and (hashes := _GSM_HASH_RE.findall(text)):
        return hashes[-1].strip()
    if explicit := _EXACT_ANSWER_RE.findall(text):
        return explicit[-1].strip().splitlines()[0].strip()
    for line in reversed(text.strip().splitlines()[-5:]):
        if stripped := line.strip():
            nums = _NUMBER_TOKEN_RE.findall(stripped) if prefer_number else ()
            return nums[-1] if nums else stripped
    return None


def extract_math_answer(text: str) -> str | None:
    """Extract a general math answer from ``\\boxed{}``, ``####``, or final lines."""
    return _extract_answer(text, include_hash=True, prefer_number=True)


def extract_short_answer(text: str) -> str | None:
    """Extract a concise final answer string for short-answer benchmarks like HLE."""
    return _extract_answer(text, include_hash=False, prefer_number=False)


def normalize_math_expr(expr: str) -> str:
    """Canonicalize a LaTeX or plain-text mathematical expression for comparison."""
    text = str(expr).strip()
    if not text:
        return ""
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    for old, new in _LATEX_REPLACEMENTS:
        text = text.replace(old, new)
    text = _unwrap_regex(_LATEX_TEXT_WRAP_RE, re.sub(r"\\(?:d|t)frac\b", r"\\frac", text))
    text = re.sub(r"\s+", "", _THOUSANDS_RE.sub("", text.strip().rstrip(".")))
    return text[1:] if text.startswith("+") and len(text) > 1 else text


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left, right = _eval_ast_node(node.left), _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and len(node.args) == 1
        and not node.keywords
    ):
        return _SAFE_FUNCS[node.func.id](_eval_ast_node(node.args[0]))
    raise ValueError("unsupported AST node")


def _safe_eval_math_float(expr: str) -> float | None:
    """Evaluate a simple numeric/LaTeX arithmetic expression without ``eval()``."""
    norm = normalize_math_expr(expr)
    if not norm:
        return None
    is_percent, norm = norm.endswith("%"), norm[:-1] if norm.endswith("%") else norm
    for _ in range(6):
        if (replaced := _LATEX_SQRT_RE.sub(r"sqrt(\1)", _LATEX_FRAC_RE.sub(r"((\1)/(\2))", norm))) == norm:
            break
        norm = replaced
    norm = norm.replace("\\pi", "pi").replace("^", "**")
    norm = re.sub(r"(\))(\d|pi|sqrt|\()", r"\1*\2", re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", norm))
    try:
        if re.fullmatch(r"-?\d+(?:/\d+)?", norm):
            val = float(fractions.Fraction(norm))
            return val / 100.0 if is_percent else val
        result = _eval_ast_node(ast.parse(norm, mode="eval"))
    except Exception:
        return None
    return (result / 100.0 if is_percent else result) if math.isfinite(result) else None


def grade_math_expr(pred: str | None, gold: str | int | float | collections.abc.Sequence[tp.Any]) -> bool:
    """Compare an extracted mathematical prediction against one or more gold answers."""
    if pred is None or not (pred_norm := normalize_math_expr(pred)):
        return False
    gold_candidates = [gold] if isinstance(gold, str | int | float) else list(gold)
    pred_num = _safe_eval_math_float(pred_norm)
    for candidate in gold_candidates:
        if not (gold_norm := normalize_math_expr(str(candidate))):
            continue
        if pred_norm.lower() == gold_norm.lower() or (
            pred_num is not None
            and (gold_num := _safe_eval_math_float(gold_norm)) is not None
            and abs(pred_num - gold_num) <= 1e-6 * max(1.0, abs(gold_num))
        ):
            return True
    return False


def normalize_number_candidate(candidate: str) -> str | None:
    """Normalize a raw numeric candidate string (stripping ``=``, ``$``, ``,``)."""
    if not (candidate := candidate.strip()):
        return None
    if "=" in candidate:
        candidate = candidate.rsplit("=", maxsplit=1)[-1].strip()
    match = _NUMBER_TOKEN_RE.search(candidate.replace("$", "").replace(",", "").rstrip("."))
    return match.group(0) if match is not None else None


def _format_numeric_value(value: float) -> str | None:
    if not math.isfinite(value) or abs(value) > 1e18:
        return None
    if abs(value - round(value)) <= 1e-12:
        return str(round(value))
    formatted = f"{value:.12f}".rstrip("0").rstrip(".")
    return "0" if formatted in {"", "-0"} else formatted


def _normalize_boxed_numeric_candidate(boxed: str) -> str | None:
    """Extract a numeric value from a ``\\boxed{...}`` body, handling nested LaTeX safely."""
    if "{" not in boxed and "}" not in boxed:
        return normalize_number_candidate(boxed)
    if not (rhs := boxed.rsplit("=", maxsplit=1)[-1].strip() if "=" in boxed else boxed.strip()):
        return None
    cleaned = _unwrap_regex(_NESTED_TEXT_WRAP_RE, rhs.replace("{,}", ",").replace("\\$", "$"))
    if not any(c in cleaned for c in "\\{}"):
        tokens = _NUMBER_TOKEN_RE.findall(cleaned.replace("$", "").replace(",", "").rstrip("."))
        if len(tokens) == 1:
            return tokens[0]
    evaluated = _safe_eval_math_float(cleaned)
    return _format_numeric_value(evaluated) if evaluated is not None else None


def extract_numeric_math_answer(generation: str) -> str | None:
    """Extract a numeric answer for GSM-like tasks (``####``, ``\\boxed{}``, or last number)."""
    if (strict_match := _STRICT_MATH_ANSWER_RE.search(generation)) is not None:
        return normalize_number_candidate(strict_match.group(1))
    for boxed in reversed(extract_all_boxed(generation)):
        if (boxed_value := _normalize_boxed_numeric_candidate(boxed)) is not None:
            return boxed_value
    nums = _NUMBER_TOKEN_RE.findall(generation)
    return normalize_number_candidate(nums[-1]) if nums else None


def normalize_math_generation(generation: str) -> str:
    """Ensure a GSM-like math generation ends with a ``#### <answer>`` marker when extractable."""
    if _STRICT_MATH_ANSWER_RE.search(generation) is not None or (ans := extract_numeric_math_answer(generation)) is None:
        return generation
    normalized = generation.rstrip()
    return f"{normalized}\n#### {ans}" if normalized else f"#### {ans}"


def resolve_eval_output_dir(output_dir: str | Path | None, default_subdir: str) -> Path:
    """Resolve and create an evaluation output directory (falling back to tempdir)."""
    out = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / default_subdir
    out.mkdir(parents=True, exist_ok=True)
    return out


def emit_eval_progress(
    benchmark: str,
    completed: int,
    total: int,
    metrics: dict[str, float],
    *,
    progress_callback: ProgressCallback | None,
    tracker: EvalTracker | None,
    logger: tp.Any,
    label: str = "Progress",
) -> None:
    """Forward intermediate evaluation progress safely to callback and tracker."""
    if progress_callback is not None:
        try:
            progress_callback(benchmark, completed, total, dict(metrics))
        except Exception as exc:
            logger.debug("%s callback failed for %s: %s", label, benchmark, exc)
    if tracker is not None:
        tracker.log_progress(benchmark, completed=completed, total=total, metrics=metrics)
