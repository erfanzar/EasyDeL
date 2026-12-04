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

"""Official async OpenAI ``/v1/chat/completions`` benchmark evaluator.

Evaluates models served behind any OpenAI-compatible HTTP endpoint (such as
EasyDeL's ``eSurgeApiServer``) across competition math, PhD science,
instruction following, and code generation benchmarks:

- **Math**: ``aime24``, ``aime25``, ``amc23``, ``math500``, ``hmmt_feb25``,
  ``olympiadbench_math``, ``gsm8k_cot``
- **Science & IFEval**: ``gpqa_diamond``, ``mmlu_pro``, ``supergpqa``,
  ``hle_text``, ``ifeval``
- **Coding**: ``lcb_v6``, ``livecodebench``, ``humaneval_plus``, ``mbpp_plus``

Key capabilities:
- Streaming SSE async client with configurable concurrency, retries, and
  ``reasoning_effort`` / ``enable_thinking`` chat-template kwargs.
- Resumable per-completion JSONL checkpoints (``<name>_raw.jsonl``) and
  summary caching (``<name>_summary.json``).
- Comprehensive metrics: ``avg_at_k``, ``maj_at_k``, ``pass_at_k``,
  ``pass_given_stop`` (``pass|stop``), ``trunc_pct``, and ``agg_tok_per_s``.
- Isolated temporary-directory subprocess Python code execution for
  LiveCodeBench and EvalPlus (HumanEval+ / MBPP+).
- Pure-Python Google IFEval programmatic verifiable instruction grading.
- Live progress callback and optional :class:`EvalTracker` streaming.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import collections
import collections.abc
import concurrent.futures
import fractions
import json
import math
import operator
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import typing as tp
import zlib
from dataclasses import dataclass
from pathlib import Path

from eformer.loggings import get_logger

from .benchmark_registry import BenchmarkSpec, get_benchmark_spec

if tp.TYPE_CHECKING:
    from .eval_tracker import EvalTracker

logger = get_logger("ApiBenchmarks")

ProgressCallback = tp.Callable[[str, int, int, dict[str, float]], None]

_BOXED_RE = re.compile(r"\\boxed\{")
_ANSWER_LETTER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|correct\s+answer|answer)\s*(?:is|:)?\s*[\(\[\*\\]*(?:boxed\{)?\s*([A-J])\b",
    re.IGNORECASE,
)
_EXACT_ANSWER_RE = re.compile(
    r"(?:exact\s+answer|final\s+answer|the\s+answer\s+is)\s*(?:is|:)\s*(.+)",
    re.IGNORECASE,
)
_GSM_HASH_RE = re.compile(r"####\s*([^\n]+)")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\b\w+\b")
_BULLET_RE = re.compile(r"^\s*(?:\*|-)\s+\S+", re.MULTILINE)
_HIGHLIGHT_RE = re.compile(r"\*[^*\n]+\*")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]\n]+\]")
_TITLE_RE = re.compile(r"<<[^<>\n]+>>")
_NUMBER_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_LATEX_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}")

_CONSTRAINED_RESPONSES = (
    "my answer is yes.",
    "my answer is no.",
    "my answer is maybe.",
)

_SAFE_BINOPS: dict[type[ast.operator], tp.Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], tp.Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, tp.Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
}
_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


@dataclass(slots=True)
class ApiBenchmarkConfig:
    """Configuration for running OpenAI-API benchmarks.

    Attributes:
        openai_url: OpenAI-compatible API base URL (e.g. ``"http://127.0.0.1:11556/v1"``).
        model: Served model identifier sent in the ``"model"`` payload field.
        api_key: Optional bearer token for ``Authorization`` header.
        k: Optional override for samples per problem (uses benchmark ``default_k`` when ``None``).
        max_tokens: Optional override for max generated tokens per sample (uses
            benchmark ``default_max_tokens`` when ``None``).
        temperature: Optional sampling temperature override (uses benchmark default when ``None``).
        top_p: Optional nucleus sampling override (uses benchmark default when ``None``).
        reasoning_effort: Optional reasoning effort level forwarded in
            ``chat_template_kwargs`` (e.g. ``"none"``, ``"low"``, ``"medium"``,
            ``"high"``, ``"xhigh"``).
        enable_thinking: Optional explicit ``enable_thinking`` flag for
            ``chat_template_kwargs``. Defaults to ``True`` when ``reasoning_effort``
            is set to anything other than ``"none"``.
        concurrency: Maximum concurrent streaming requests in flight.
        limit: Optional cap on items evaluated per benchmark.
        max_retries: Retry attempts per request on transient HTTP/network failures.
        code_timeout_s: Per-test subprocess timeout in seconds for code execution benchmarks.
        output_dir: Directory where resumable ``*_raw.jsonl``, ``*_records.jsonl``,
            and ``*_summary.json`` files are persisted.
        overwrite: Ignore existing cached ``*_summary.json`` and ``*_raw.jsonl`` files.
        system_prompt: Optional system message prepended to every prompt.
        seed: Deterministic seed used when shuffling multiple-choice options.
        connect_timeout_s: HTTP connect timeout in seconds.
        read_timeout_s: HTTP streaming read timeout in seconds.
    """

    openai_url: str
    model: str = "default"
    api_key: str = ""
    k: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    reasoning_effort: str | None = None
    enable_thinking: bool | None = None
    concurrency: int = 64
    limit: int | None = None
    max_retries: int = 3
    code_timeout_s: float = 6.0
    output_dir: str | Path | None = None
    overwrite: bool = False
    system_prompt: str | None = None
    seed: int = 42
    connect_timeout_s: float = 30.0
    read_timeout_s: float = 600.0


# ---------------------------------------------------------------------------
# Answer extraction and normalization
# ---------------------------------------------------------------------------


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the final balanced ``\\boxed{...}`` expression."""
    if not text:
        return None
    starts = [match.end() for match in _BOXED_RE.finditer(text)]
    if not starts:
        return None
    pos = starts[-1]
    depth = 1
    chars: list[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        chars.append(ch)
        pos += 1
    if depth != 0:
        return None
    return "".join(chars).strip()


def extract_math_int(text: str) -> int | None:
    """Extract the final integer answer from a math completion (e.g. AIME)."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    candidate = boxed if boxed is not None else text[-300:]
    cleaned = _THOUSANDS_RE.sub("", candidate or "")
    nums = re.findall(r"-?\d+", cleaned)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except ValueError:
        return None


def extract_math_answer(text: str) -> str | None:
    """Extract a general math answer from ``\\boxed{}``, ``####``, or final lines."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    hashes = _GSM_HASH_RE.findall(text)
    if hashes:
        return hashes[-1].strip()
    explicit = _EXACT_ANSWER_RE.findall(text)
    if explicit:
        return explicit[-1].strip().splitlines()[0].strip()
    for line in reversed(text.strip().splitlines()[-5:]):
        stripped = line.strip()
        if stripped:
            nums = _NUMBER_TOKEN_RE.findall(stripped)
            if nums:
                return nums[-1]
            return stripped
    return None


def normalize_math_expr(expr: str) -> str:
    """Canonicalize a LaTeX or plain-text mathematical expression for comparison."""
    text = str(expr).strip()
    if not text:
        return ""
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    text = text.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    text = text.replace("\\quad", "").replace("\\qquad", "")
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("−", "-")
    text = text.replace("\\%", "%")
    text = re.sub(r"\\(?:d|t)frac\b", r"\\frac", text)

    # Unwrap nested \text{...} / \mathrm{...} wrappers.
    for _ in range(4):
        new_text = _LATEX_TEXT_WRAP_RE.sub(r"\1", text)
        if new_text == text:
            break
        text = new_text

    # Strip trailing period and spaces around tokens.
    text = text.strip().rstrip(".")
    text = _THOUSANDS_RE.sub("", text)
    text = re.sub(r"\s+", "", text)
    if text.startswith("+") and len(text) > 1:
        text = text[1:]
    return text


def _safe_eval_math_float(expr: str) -> float | None:
    """Evaluate a simple numeric/LaTeX arithmetic expression without ``eval()``."""
    norm = normalize_math_expr(expr)
    if not norm:
        return None

    # Handle percentages (e.g. "25%").
    is_percent = norm.endswith("%")
    if is_percent:
        norm = norm[:-1]

    # Convert simple \frac{a}{b} and \sqrt{a} iteratively into arithmetic syntax.
    for _ in range(6):
        replaced = _LATEX_FRAC_RE.sub(r"((\1)/(\2))", norm)
        replaced = _LATEX_SQRT_RE.sub(r"sqrt(\1)", replaced)
        if replaced == norm:
            break
        norm = replaced

    norm = norm.replace("\\pi", "pi").replace("^", "**")
    # Insert implicit multiplication for cases like "2pi" or "3sqrt(2)" or "2(3)".
    norm = re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", norm)
    norm = re.sub(r"(\))(\d|pi|sqrt|\()", r"\1*\2", norm)

    try:
        # Try exact Fraction first for plain integer/rational expressions.
        if re.fullmatch(r"-?\d+(?:/\d+)?", norm):
            val = float(fractions.Fraction(norm))
            return val / 100.0 if is_percent else val
        tree = ast.parse(norm, mode="eval")
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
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
            return _SAFE_FUNCS[node.func.id](_eval_node(node.args[0]))
        raise ValueError("unsupported AST node")

    try:
        result = _eval_node(tree)
    except Exception:
        return None
    if not math.isfinite(result):
        return None
    return result / 100.0 if is_percent else result


def grade_math_expr(pred: str | None, gold: str | int | float | collections.abc.Sequence[tp.Any]) -> bool:
    """Compare an extracted mathematical prediction against one or more gold answers."""
    if pred is None:
        return False
    gold_candidates = [gold] if isinstance(gold, str | int | float) else list(gold)
    pred_norm = normalize_math_expr(pred)
    if not pred_norm:
        return False
    pred_num = _safe_eval_math_float(pred_norm)

    for candidate in gold_candidates:
        gold_norm = normalize_math_expr(str(candidate))
        if not gold_norm:
            continue
        if pred_norm.lower() == gold_norm.lower():
            return True
        if pred_num is not None:
            gold_num = _safe_eval_math_float(gold_norm)
            if gold_num is not None:
                tol = 1e-6 * max(1.0, abs(gold_num))
                if abs(pred_num - gold_num) <= tol:
                    return True
    return False


def extract_mcqa_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Extract a single multiple-choice option letter from a model completion."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed:
        cleaned = normalize_math_expr(boxed).upper()
        match = re.search(rf"(?<![A-Z])([{valid_letters}])(?![A-Z])", cleaned)
        if match:
            return match.group(1)
    matches = _ANSWER_LETTER_RE.findall(text)
    if matches:
        letter = matches[-1].upper()
        if letter in valid_letters:
            return letter
    for line in reversed(text.strip().splitlines()[-5:]):
        match = re.search(rf"(?:^|[\s\(\[\*])([{valid_letters}])(?:[\.\)\]\*:]|\s*$)", line.strip().upper())
        if match:
            return match.group(1)
    return None


def extract_short_answer(text: str) -> str | None:
    """Extract a concise final answer string for short-answer benchmarks like HLE."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    explicit = _EXACT_ANSWER_RE.findall(text)
    if explicit:
        return explicit[-1].strip().splitlines()[0].strip()
    for line in reversed(text.strip().splitlines()[-5:]):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def grade_short_answer(pred: str | None, gold: str | collections.abc.Sequence[str]) -> bool:
    """Grade a short-answer response via normalized string match and math fallback."""
    if pred is None:
        return False
    gold_candidates = [gold] if isinstance(gold, str) else list(gold)
    clean_pred = re.sub(r"\s+", " ", pred.strip().strip("*`\"'")).strip().rstrip(".").lower()
    if not clean_pred:
        return False
    for candidate in gold_candidates:
        clean_gold = re.sub(r"\s+", " ", str(candidate).strip().strip("*`\"'")).strip().rstrip(".").lower()
        if clean_pred == clean_gold:
            return True
    return grade_math_expr(pred, gold_candidates)


def extract_python_code(text: str) -> str:
    """Extract the final fenced Python code block (or raw text if unfenced)."""
    blocks = _CODE_BLOCK_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()


# ---------------------------------------------------------------------------
# Programmatic Google IFEval instruction-following grader
# ---------------------------------------------------------------------------


def _check_relation(actual: int, target: int, relation: str) -> bool:
    rel = str(relation or "at least").strip().lower()
    if rel in {"less than", "strictly less than", "<"}:
        return actual < target
    if rel in {"at most", "less than or equal to", "<="}:
        return actual <= target
    if rel in {"more than", "greater than", ">"}:
        return actual > target
    if rel in {"equal to", "exactly", "=="}:
        return actual == target
    # Default IFEval relation: "at least" (>=).
    return actual >= target


def _count_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [part for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
    return len(parts)


def grade_ifeval_instruction(response: str, instruction_id: str, kwargs: collections.abc.Mapping[str, tp.Any]) -> bool:
    """Programmatically verify a single Google IFEval constraint."""
    clean_kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    text = response or ""
    stripped = text.strip()
    lower = text.lower()

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "detectable_format:number_highlighted_sections":
        target = int(clean_kw.get("num_highlights", 1))
        return len(_HIGHLIGHT_RE.findall(text)) >= target

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(clean_kw.get("section_spliter") or "SECTION").strip()
        target = int(clean_kw.get("num_sections", 1))
        pattern = re.compile(rf"\b{re.escape(splitter)}\s+\d+", re.IGNORECASE)
        return len(pattern.findall(text)) >= target

    if instruction_id == "detectable_format:json_format":
        candidate = stripped
        match = _JSON_BLOCK_RE.fullmatch(candidate)
        if match:
            candidate = match.group(1).strip()
        try:
            json.loads(candidate)
            return True
        except ValueError:
            return False

    if instruction_id == "detectable_format:title":
        return bool(_TITLE_RE.search(text))

    if instruction_id == "detectable_format:number_bullet_lists":
        target = int(clean_kw.get("num_bullets", 1))
        return len(_BULLET_RE.findall(text)) == target

    if instruction_id == "detectable_format:constrained_response":
        return any(option in stripped.lower() for option in _CONSTRAINED_RESPONSES)

    if instruction_id == "detectable_content:number_placeholders":
        target = int(clean_kw.get("num_placeholders", 1))
        return len(_PLACEHOLDER_RE.findall(text)) >= target

    if instruction_id == "detectable_content:postscript":
        marker = str(clean_kw.get("postscript_marker") or "P.S.").strip()
        escaped = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(rf"(?:^|\n)\s*{escaped}", text, re.IGNORECASE))

    if instruction_id == "length_constraints:number_words":
        target = int(clean_kw.get("num_words", 0))
        relation = str(clean_kw.get("relation", "at least"))
        return _check_relation(len(_WORD_RE.findall(text)), target, relation)

    if instruction_id == "length_constraints:number_sentences":
        target = int(clean_kw.get("num_sentences", 0))
        relation = str(clean_kw.get("relation", "at least"))
        return _check_relation(_count_sentences(text), target, relation)

    if instruction_id == "length_constraints:number_paragraphs":
        target = int(clean_kw.get("num_paragraphs", 1))
        paragraphs = [p.strip() for p in re.split(r"\s*\*\*\*\s*", stripped) if p.strip()]
        return len(paragraphs) == target

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        target_paras = int(clean_kw.get("num_paragraphs", 1))
        nth = int(clean_kw.get("nth_paragraph", 1))
        first_word = str(clean_kw.get("first_word", "")).strip().lower()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
        if len(paragraphs) != target_paras or nth < 1 or nth > len(paragraphs):
            return False
        words = _WORD_RE.findall(paragraphs[nth - 1])
        return bool(words) and words[0].lower() == first_word

    if instruction_id == "keywords:existence":
        keywords = [str(k).lower() for k in (clean_kw.get("keywords") or []) if str(k).strip()]
        return all(re.search(rf"\b{re.escape(kw)}\b", lower) is not None for kw in keywords)

    if instruction_id == "keywords:frequency":
        keyword = str(clean_kw.get("keyword", "")).strip().lower()
        target = int(clean_kw.get("frequency", 1))
        relation = str(clean_kw.get("relation", "at least"))
        if not keyword:
            return False
        count = len(re.findall(rf"\b{re.escape(keyword)}\b", lower))
        return _check_relation(count, target, relation)

    if instruction_id == "keywords:forbidden_words":
        forbidden = [str(k).lower() for k in (clean_kw.get("forbidden_words") or []) if str(k).strip()]
        return all(re.search(rf"\b{re.escape(word)}\b", lower) is None for word in forbidden)

    if instruction_id == "keywords:letter_frequency":
        letter = str(clean_kw.get("letter", "")).strip().lower()
        target = int(clean_kw.get("let_frequency", 1))
        relation = str(clean_kw.get("let_relation", "at least"))
        if len(letter) != 1:
            return False
        return _check_relation(lower.count(letter), target, relation)

    if instruction_id == "change_case:english_capital":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters)

    if instruction_id == "change_case:english_lowercase":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters)

    if instruction_id == "change_case:capital_word_frequency":
        target = int(clean_kw.get("capital_frequency", 1))
        relation = str(clean_kw.get("capital_relation", "at least"))
        cap_words = [w for w in _WORD_RE.findall(text) if any(c.isalpha() for c in w) and w.isupper()]
        return _check_relation(len(cap_words), target, relation)

    if instruction_id == "startend:end_checker":
        phrase = str(clean_kw.get("end_phrase", "")).strip().lower()
        return bool(phrase) and stripped.lower().rstrip("\"' ").endswith(phrase.rstrip("\"' "))

    if instruction_id == "startend:quotation":
        return len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"')

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(clean_kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(prompt_to_repeat) and stripped.lower().startswith(prompt_to_repeat)

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in stripped.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "language:response_language":
        target_lang = str(clean_kw.get("language", "en")).strip().lower()
        try:
            import langdetect  # type: ignore[import-not-found]

            detected = str(langdetect.detect(stripped)).lower()
            return detected == target_lang or detected.startswith(f"{target_lang}-")
        except Exception:
            if not stripped:
                return False
            if target_lang == "en":
                ascii_alpha = sum(1 for ch in stripped if ch.isascii() and ch.isalpha())
                total_alpha = sum(1 for ch in stripped if ch.isalpha())
                return total_alpha > 0 and (ascii_alpha / total_alpha) >= 0.85
            return True

    logger.debug("Unrecognized IFEval instruction_id %r; marking False.", instruction_id)
    return False


def grade_ifeval(response: str, item: collections.abc.Mapping[str, tp.Any]) -> tuple[bool, float, list[bool]]:
    """Grade an IFEval item, returning ``(strict_prompt_ok, inst_level_acc, per_inst_flags)``."""
    inst_ids = list(item.get("instruction_id_list") or [])
    kw_list = list(item.get("kwargs") or [])
    if not inst_ids:
        return False, 0.0, []
    flags: list[bool] = []
    for idx, inst_id in enumerate(inst_ids):
        kw = kw_list[idx] if idx < len(kw_list) and isinstance(kw_list[idx], collections.abc.Mapping) else {}
        flags.append(grade_ifeval_instruction(response, str(inst_id), kw))
    strict_ok = all(flags)
    inst_acc = sum(flags) / len(flags)
    return strict_ok, inst_acc, flags


# ---------------------------------------------------------------------------
# Isolated subprocess code execution graders (LiveCodeBench & EvalPlus)
# ---------------------------------------------------------------------------


def grade_livecodebench_code(code: str, item: collections.abc.Mapping[str, tp.Any], *, timeout_s: float = 6.0) -> bool:
    """Execute generated Python code in an isolated temp directory against LiveCodeBench tests."""
    tests = item.get("tests") or []
    if not code.strip() or not tests:
        return False
    starter = str(item.get("starter_code") or "").strip()
    fn_name = (item.get("metadata") or {}).get("func_name")

    with tempfile.TemporaryDirectory(prefix="easydel_lcb_") as td:
        sol_path = Path(td) / "solution.py"
        if starter and fn_name:
            harness = (
                "import json, sys\n"
                "from typing import *\n"
                "from collections import *\n"
                "import math, heapq, bisect, itertools, functools\n"
                f"{code}\n\n"
                "tests = json.loads(sys.stdin.read())\n"
                "sol = Solution() if 'Solution' in globals() else None\n"
                f"fn = getattr(sol, {fn_name!r}) if sol is not None and hasattr(sol, {fn_name!r}) "
                f"else globals().get({fn_name!r})\n"
                "assert fn is not None, 'function not found'\n"
                "for t in tests:\n"
                "    raw_in = t['input'].splitlines()\n"
                "    args = [json.loads(x) for x in raw_in if x.strip() != '']\n"
                "    expected = json.loads(t['output'])\n"
                "    got = fn(*args)\n"
                "    if got != expected:\n"
                "        sys.exit(1)\n"
            )
            sol_path.write_text(harness, encoding="utf-8")
            try:
                res = subprocess.run(
                    [sys.executable, str(sol_path)],
                    input=json.dumps(tests),
                    capture_output=True,
                    text=True,
                    timeout=max(timeout_s, len(tests) * 0.5),
                    cwd=td,
                    check=False,
                )
                return res.returncode == 0
            except Exception:
                return False

        sol_path.write_text(code, encoding="utf-8")
        for test_case in tests:
            try:
                res = subprocess.run(
                    [sys.executable, str(sol_path)],
                    input=str(test_case.get("input", "")),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                    check=False,
                )
            except Exception:
                return False
            if res.returncode != 0:
                return False
            got_lines = [line.rstrip() for line in res.stdout.strip().splitlines()]
            exp_lines = [line.rstrip() for line in str(test_case.get("output", "")).strip().splitlines()]
            if got_lines != exp_lines:
                return False
        return True


def grade_evalplus_code(code: str, item: collections.abc.Mapping[str, tp.Any], *, timeout_s: float = 6.0) -> bool:
    """Execute generated Python code in an isolated temp directory against HumanEval+ / MBPP+ tests."""
    if not code.strip():
        return False

    entry_point = str(item.get("entry_point") or "").strip()
    starter_prompt = str(item.get("starter_code") or "")
    test_imports = item.get("test_imports") or []
    test_list = item.get("test_list") or []
    test_script = str(item.get("test") or "")

    script_parts: list[str] = []
    if test_imports:
        script_parts.extend(str(imp) for imp in test_imports if str(imp).strip())

    # If the model returned only a function body/continuation without `def <entry_point>`,
    # prepend the starter signature prompt; otherwise include any top-level imports from it.
    if entry_point and starter_prompt:
        defines_entry = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, re.MULTILINE))
        if defines_entry:
            import_lines = [
                line for line in starter_prompt.splitlines() if line.lstrip().startswith(("import ", "from "))
            ]
            if import_lines:
                script_parts.append("\n".join(import_lines))
            script_parts.append(code)
        else:
            script_parts.append(starter_prompt.rstrip() + "\n" + code)
    else:
        script_parts.append(code)

    if test_script.strip():
        script_parts.append(test_script)
        if entry_point and re.search(r"^\s*def\s+check\s*\(", test_script, re.MULTILINE):
            script_parts.append(f"check({entry_point})")
    if test_list:
        script_parts.extend(str(assertion) for assertion in test_list if str(assertion).strip())

    if not test_script.strip() and not test_list:
        return False

    full_script = "\n\n".join(part for part in script_parts if part.strip()) + "\n"
    with tempfile.TemporaryDirectory(prefix="easydel_evalplus_") as td:
        sol_path = Path(td) / "solution.py"
        sol_path.write_text(full_script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, str(sol_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False


def grade_completion(
    benchmark: str,
    text: str,
    item: collections.abc.Mapping[str, tp.Any],
    *,
    code_timeout_s: float = 6.0,
) -> tuple[tp.Any, bool, dict[str, tp.Any]]:
    """Grade a single completion text according to the benchmark's registered grader.

    Args:
        benchmark: Benchmark identifier or alias.
        text: Model completion text (falling back to reasoning text when empty).
        item: Normalized item dict containing ground-truth answers or tests.
        code_timeout_s: Subprocess execution timeout for coding benchmarks.

    Returns:
        Tuple ``(prediction, is_correct, extra_metadata)``.
    """
    spec = get_benchmark_spec(benchmark)
    grader = spec.grader if spec is not None else str(item.get("grader") or "math_expr")

    if grader == "math_int":
        pred_int = extract_math_int(text)
        ok = pred_int is not None and pred_int == int(item["answer"])
        return pred_int, ok, {}

    if grader == "math_expr":
        pred_expr = extract_math_answer(text)
        ok = grade_math_expr(pred_expr, item["answer"])
        norm_pred = normalize_math_expr(pred_expr) if pred_expr is not None else None
        return norm_pred or pred_expr, ok, {}

    if grader == "mcqa":
        num_opts = int(item.get("num_options") or 10)
        valid_letters = "ABCDEFGHIJ"[: max(2, min(10, num_opts))]
        pred_let = extract_mcqa_letter(text, valid_letters=valid_letters)
        gold = str(item["answer"]).strip().upper()
        ok = pred_let is not None and pred_let == gold
        return pred_let, ok, {}

    if grader == "short_answer":
        pred_str = extract_short_answer(text)
        ok = grade_short_answer(pred_str, item["answer"])
        return pred_str, ok, {}

    if grader == "ifeval":
        strict_ok, inst_acc, flags = grade_ifeval(text, item)
        return f"ifeval_{sum(flags)}/{len(flags)}", strict_ok, {"inst_level_acc": inst_acc, "inst_flags": flags}

    if grader == "livecodebench":
        code = extract_python_code(text)
        ok = grade_livecodebench_code(code, item, timeout_s=code_timeout_s)
        return f"code_{len(code)}B", ok, {}

    if grader == "evalplus":
        code = extract_python_code(text)
        ok = grade_evalplus_code(code, item, timeout_s=code_timeout_s)
        return f"code_{len(code)}B", ok, {}

    return None, False, {}


# ---------------------------------------------------------------------------
# Dataset loaders for all registered API benchmarks
# ---------------------------------------------------------------------------


def _parse_int_answer(raw: tp.Any) -> int:
    cleaned = _THOUSANDS_RE.sub("", str(raw).strip())
    match = re.search(r"-?\d+", cleaned)
    if not match:
        raise ValueError(f"Could not parse integer answer from {raw!r}")
    return int(match.group(0))


def _decode_lcb_private_tests(raw: str) -> list[dict[str, tp.Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    try:
        data = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        parsed = json.loads(pickle.loads(data))
        if isinstance(parsed, list):
            return parsed
    except Exception:
        return []
    return []


def _format_mcqa_prompt(question: str, options: collections.abc.Sequence[str]) -> tuple[str, int]:
    letters = "ABCDEFGHIJ"
    capped = list(options)[: len(letters)]
    opt_block = "\n".join(f"({letters[idx]}) {opt}" for idx, opt in enumerate(capped))
    prompt = (
        f"Question:\n{question}\n\nOptions:\n{opt_block}\n\n"
        "Reason carefully and give the single correct option letter inside \\boxed{} (e.g. \\boxed{A})."
    )
    return prompt, len(capped)


def _load_aime24(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    items = [
        {
            "id": f"aime24_{row.get('id', idx)}",
            "benchmark": "aime24",
            "prompt": (
                f"{row['problem']}\n\nSolve this problem step by step. Put your final integer answer inside \\boxed{{}}."
            ),
            "answer": _parse_int_answer(row["answer"]),
        }
        for idx, row in enumerate(ds)
    ]
    return items[: int(limit)] if limit is not None else items


def _load_aime25(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    items: list[dict[str, tp.Any]] = []
    for subset in ("AIME2025-I", "AIME2025-II"):
        ds = load_dataset("opencompass/AIME2025", subset, split="test")
        for idx, row in enumerate(ds):
            items.append(
                {
                    "id": f"{subset}_{idx + 1}",
                    "benchmark": "aime25",
                    "prompt": (
                        f"{row['question']}\n\n"
                        "Solve this problem step by step. Put your final integer answer inside \\boxed{}."
                    ),
                    "answer": _parse_int_answer(row["answer"]),
                }
            )
            if limit is not None and len(items) >= int(limit):
                return items
    return items


def _load_amc23(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("math-ai/amc23", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        items.append(
            {
                "id": f"amc23_{row.get('id', idx)}",
                "benchmark": "amc23",
                "prompt": (
                    f"{row['question']}\n\nSolve this problem step by step. Put your final answer inside \\boxed{{}}."
                ),
                "answer": str(row["answer"]).strip(),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_math500(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        items.append(
            {
                "id": str(row.get("unique_id") or f"math500_{idx}"),
                "benchmark": "math500",
                "subject": row.get("subject", ""),
                "level": row.get("level", ""),
                "prompt": (
                    f"{row['problem']}\n\nSolve this problem step by step. Put your final answer inside \\boxed{{}}."
                ),
                "answer": str(row["answer"]).strip(),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_hmmt_feb25(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("MathArena/hmmt_feb_2025", split="train")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        problem = row.get("problem") or row.get("question") or ""
        items.append(
            {
                "id": f"hmmt_feb25_{row.get('problem_idx', row.get('id', idx))}",
                "benchmark": "hmmt_feb25",
                "prompt": (f"{problem}\n\nSolve this problem step by step. Put your final answer inside \\boxed{{}}."),
                "answer": str(row["answer"]).strip(),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_olympiadbench_math(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        raw_ans = row.get("final_answer")
        if isinstance(raw_ans, list):
            ans: tp.Any = [str(a).strip() for a in raw_ans if str(a).strip()]
        else:
            ans = str(raw_ans or "").strip()
        items.append(
            {
                "id": f"olympiadbench_{row.get('id', idx)}",
                "benchmark": "olympiadbench_math",
                "subfield": row.get("subfield", ""),
                "prompt": (
                    f"{row['question']}\n\nSolve this problem step by step. Put your final answer inside \\boxed{{}}."
                ),
                "answer": ans,
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_gsm8k_cot(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        raw_ans = str(row["answer"])
        hashes = _GSM_HASH_RE.findall(raw_ans)
        gold = hashes[-1].strip() if hashes else raw_ans.strip()
        items.append(
            {
                "id": f"gsm8k_cot_{idx}",
                "benchmark": "gsm8k_cot",
                "prompt": (
                    f"{row['question']}\n\n"
                    "Solve this problem step by step. Put your final numerical answer inside \\boxed{}."
                ),
                "answer": gold,
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_gpqa_diamond(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    from datasets import load_dataset

    items: list[dict[str, tp.Any]] = []
    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        rng = random.Random(seed)
        letters = "ABCD"
        for idx, row in enumerate(ds):
            correct = str(row["Correct Answer"]).strip()
            choices = [
                correct,
                str(row["Incorrect Answer 1"]).strip(),
                str(row["Incorrect Answer 2"]).strip(),
                str(row["Incorrect Answer 3"]).strip(),
            ]
            rng.shuffle(choices)
            gold_letter = letters[choices.index(correct)]
            prompt, num_opts = _format_mcqa_prompt(str(row["Question"]).strip(), choices)
            items.append(
                {
                    "id": f"gpqa_diamond_{row.get('Record ID', idx)}",
                    "benchmark": "gpqa_diamond",
                    "domain": row.get("High-level domain", ""),
                    "prompt": prompt,
                    "answer": gold_letter,
                    "num_options": num_opts,
                }
            )
            if limit is not None and len(items) >= int(limit):
                break
        return items
    except Exception as primary_exc:
        logger.warning(
            "Unable to load gated Idavidrein/gpqa (%s); falling back to hendrydong/gpqa_diamond_mc.",
            primary_exc,
        )

    ds = load_dataset("hendrydong/gpqa_diamond_mc", split="test")
    for idx, row in enumerate(ds):
        sol = str(row["solution"])
        boxed = extract_last_boxed(sol) or sol
        match = re.search(r"([A-D])", boxed.upper())
        ans = match.group(1) if match else boxed.strip().upper()[:1]
        items.append(
            {
                "id": f"gpqa_diamond_{idx}",
                "benchmark": "gpqa_diamond",
                "domain": row.get("domain", ""),
                "prompt": str(row["problem"]),
                "answer": ans,
                "num_options": 4,
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_mmlu_pro(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        prompt, num_opts = _format_mcqa_prompt(str(row["question"]), row["options"])
        items.append(
            {
                "id": f"mmlu_pro_{row.get('question_id', idx)}",
                "benchmark": "mmlu_pro",
                "category": row.get("category", ""),
                "prompt": prompt,
                "answer": str(row["answer"]).strip().upper(),
                "num_options": num_opts,
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_supergpqa(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("m-a-p/SuperGPQA", split="train")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        prompt, num_opts = _format_mcqa_prompt(str(row["question"]), row["options"])
        items.append(
            {
                "id": f"supergpqa_{row.get('uuid', idx)}",
                "benchmark": "supergpqa",
                "discipline": row.get("discipline", ""),
                "difficulty": row.get("difficulty", ""),
                "prompt": prompt,
                "answer": str(row["answer_letter"]).strip().upper(),
                "num_options": num_opts,
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_hle_text(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("cais/hle", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        if row.get("image"):
            continue
        items.append(
            {
                "id": f"hle_{row.get('id', idx)}",
                "benchmark": "hle_text",
                "category": row.get("category", ""),
                "answer_type": row.get("answer_type", ""),
                "prompt": (
                    f"{row['question']}\n\nReason carefully and put your concise final answer inside \\boxed{{}}."
                ),
                "answer": str(row["answer"]).strip(),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_ifeval(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        items.append(
            {
                "id": f"ifeval_{row.get('key', idx)}",
                "benchmark": "ifeval",
                "prompt": str(row["prompt"]),
                "instruction_id_list": list(row.get("instruction_id_list") or []),
                "kwargs": list(row.get("kwargs") or []),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_livecodebench(
    *,
    files: list[str] | None = None,
    benchmark_name: str = "livecodebench",
    limit: int | None = None,
    seed: int = 42,
) -> list[dict[str, tp.Any]]:
    del seed
    from huggingface_hub import hf_hub_download

    target_files = files or ["test5.jsonl", "test6.jsonl"]
    items: list[dict[str, tp.Any]] = []
    for fname in target_files:
        path = hf_hub_download("livecodebench/code_generation_lite", filename=fname, repo_type="dataset")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            starter = str(row.get("starter_code") or "")
            if starter.strip():
                instr = (
                    "Complete the following Python starter code so it passes all test cases. "
                    "Return ONLY the complete Python solution inside a single ```python ... ``` code block.\n\n"
                    f"```python\n{starter}\n```"
                )
            else:
                instr = (
                    "Write a complete standalone Python 3 program that reads from standard input (`sys.stdin`) "
                    "and writes to standard output. Return the final solution inside a single "
                    "```python ... ``` code block."
                )
            pub_tests = json.loads(row.get("public_test_cases") or "[]")
            priv_tests = _decode_lcb_private_tests(row.get("private_test_cases") or "")
            items.append(
                {
                    "id": f"lcb_{row.get('question_id', len(items))}",
                    "benchmark": benchmark_name,
                    "difficulty": row.get("difficulty", ""),
                    "contest_date": row.get("contest_date", ""),
                    "prompt": f"{row['question_content']}\n\n{instr}",
                    "starter_code": starter,
                    "metadata": json.loads(row.get("metadata") or "{}"),
                    "tests": pub_tests + priv_tests,
                }
            )
            if limit is not None and len(items) >= int(limit):
                return items
    return items


def _load_lcb_v6(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    return _load_livecodebench(files=["test6.jsonl"], benchmark_name="lcb_v6", limit=limit, seed=seed)


def _load_humaneval_plus(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("evalplus/humanevalplus", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        starter = str(row["prompt"])
        items.append(
            {
                "id": str(row.get("task_id") or f"humaneval_plus_{idx}"),
                "benchmark": "humaneval_plus",
                "entry_point": str(row["entry_point"]),
                "starter_code": starter,
                "test": str(row["test"]),
                "prompt": (
                    "Complete the following Python function so it passes all test cases. "
                    "Return the complete Python solution inside a single ```python ... ``` code block.\n\n"
                    f"```python\n{starter}\n```"
                ),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


def _load_mbpp_plus(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    del seed
    from datasets import load_dataset

    ds = load_dataset("evalplus/mbppplus", split="test")
    items: list[dict[str, tp.Any]] = []
    for idx, row in enumerate(ds):
        test_list = list(row.get("test_list") or [])
        sample_tests = "\n".join(test_list[:3])
        prompt_body = str(row.get("prompt") or row.get("text") or "").strip()
        extra_tests = f"\n\nExample assertions:\n```python\n{sample_tests}\n```" if sample_tests else ""
        items.append(
            {
                "id": f"mbpp_plus_{row.get('task_id', idx)}",
                "benchmark": "mbpp_plus",
                "test_imports": list(row.get("test_imports") or []),
                "test_list": test_list,
                "test": str(row.get("test") or ""),
                "prompt": (
                    f"{prompt_body}{extra_tests}\n\n"
                    "Write a complete Python 3 solution inside a single ```python ... ``` code block."
                ),
            }
        )
        if limit is not None and len(items) >= int(limit):
            break
    return items


_BENCHMARK_LOADERS: dict[str, tp.Callable[..., list[dict[str, tp.Any]]]] = {
    "aime24": _load_aime24,
    "aime25": _load_aime25,
    "amc23": _load_amc23,
    "math500": _load_math500,
    "hmmt_feb25": _load_hmmt_feb25,
    "olympiadbench_math": _load_olympiadbench_math,
    "gsm8k_cot": _load_gsm8k_cot,
    "gpqa_diamond": _load_gpqa_diamond,
    "mmlu_pro": _load_mmlu_pro,
    "supergpqa": _load_supergpqa,
    "hle_text": _load_hle_text,
    "ifeval": _load_ifeval,
    "lcb_v6": _load_lcb_v6,
    "livecodebench": _load_livecodebench,
    "humaneval_plus": _load_humaneval_plus,
    "mbpp_plus": _load_mbpp_plus,
}


def load_benchmark_items(name: str, *, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    """Load official evaluation items for a registered API benchmark.

    Args:
        name: Canonical benchmark ID or alias.
        limit: Optional maximum number of items to return.
        seed: Deterministic seed used for MCQA option shuffling.

    Returns:
        List of normalized item dictionaries ready for :func:`run_api_benchmark`.

    Raises:
        ValueError: If *name* is not a supported API benchmark.
    """
    spec = get_benchmark_spec(name)
    canonical = spec.id if spec is not None else name
    loader = _BENCHMARK_LOADERS.get(canonical)
    if loader is None:
        supported = ", ".join(sorted(_BENCHMARK_LOADERS))
        raise ValueError(f"Unsupported API benchmark {name!r}. Supported: {supported}")
    return loader(limit=limit, seed=seed)


# ---------------------------------------------------------------------------
# Async streaming OpenAI /v1/chat/completions client & benchmark runner
# ---------------------------------------------------------------------------


def _normalize_openai_base_and_path(openai_url: str) -> tuple[str, str]:
    """Return ``(base_url, chat_completions_path)`` without duplicating ``/v1``."""
    cleaned = openai_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        base = cleaned[: -len("/chat/completions")]
        return base, "/chat/completions"
    if cleaned.endswith("/v1"):
        return cleaned, "/chat/completions"
    return cleaned, "/v1/chat/completions"


async def _query_one_streaming(
    client: tp.Any,
    sem: asyncio.Semaphore,
    *,
    endpoint_path: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str | None,
    enable_thinking: bool | None,
    system_prompt: str | None,
    max_retries: int,
) -> dict[str, tp.Any]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, tp.Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    ctk: dict[str, tp.Any] = {}
    if reasoning_effort is not None and str(reasoning_effort).strip():
        effort = str(reasoning_effort).strip().lower()
        if effort == "none":
            ctk["enable_thinking"] = False if enable_thinking is None else bool(enable_thinking)
        else:
            ctk["enable_thinking"] = True if enable_thinking is None else bool(enable_thinking)
            ctk["reasoning_effort"] = effort
    elif enable_thinking is not None:
        ctk["enable_thinking"] = bool(enable_thinking)
    if ctk:
        payload["chat_template_kwargs"] = ctk

    attempts = max(1, int(max_retries))
    async with sem:
        for attempt in range(attempts):
            try:
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                finish_reason: str | None = None
                usage: dict[str, tp.Any] = {}

                async with client.stream("POST", endpoint_path, json=payload) as response:
                    if response.status_code != 200:
                        await response.aread()
                        if attempt + 1 < attempts:
                            await asyncio.sleep(min(10.0, 1.5 * (attempt + 1)))
                            continue
                        return {
                            "content": "",
                            "reasoning": "",
                            "finish_reason": f"error:http_{response.status_code}",
                            "usage": {},
                        }

                    content_type = str(response.headers.get("content-type") or "").lower()
                    if "application/json" in content_type:
                        body = await response.aread()
                        parsed = json.loads(body.decode("utf-8"))
                        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
                        choices = parsed.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            finish_reason = str(c0.get("finish_reason") or "stop")
                            msg = c0.get("message") or {}
                            if msg.get("content"):
                                content_parts.append(str(msg["content"]))
                            r_text = msg.get("reasoning_content") or msg.get("reasoning")
                            if r_text:
                                reasoning_parts.append(str(r_text))
                    else:
                        async for line in response.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(chunk.get("usage"), dict):
                                usage = chunk["usage"]
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                finish_reason = str(c0["finish_reason"])
                            delta = c0.get("delta") or {}
                            r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                            if r_delta:
                                reasoning_parts.append(str(r_delta))
                            if delta.get("content"):
                                content_parts.append(str(delta["content"]))

                return {
                    "content": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                    "finish_reason": finish_reason or "stop",
                    "usage": usage,
                }
            except Exception as exc:
                if attempt + 1 >= attempts:
                    return {
                        "content": "",
                        "reasoning": "",
                        "finish_reason": f"error:{type(exc).__name__}:{exc}",
                        "usage": {},
                    }
                await asyncio.sleep(min(10.0, 1.5 * (attempt + 1)))

    return {"content": "", "reasoning": "", "finish_reason": "failed", "usage": {}}


def _is_error_finish_reason(finish_reason: str) -> bool:
    return finish_reason.startswith("error:") or finish_reason == "failed"


def _emit_progress(
    benchmark: str,
    completed: int,
    total: int,
    metrics: dict[str, float],
    *,
    progress_callback: ProgressCallback | None,
    tracker: EvalTracker | None,
) -> None:
    if progress_callback is not None:
        try:
            progress_callback(benchmark, completed, total, dict(metrics))
        except Exception as exc:
            logger.debug("Progress callback failed for %s: %s", benchmark, exc)
    if tracker is not None:
        tracker.log_progress(benchmark, completed=completed, total=total, metrics=metrics)


async def run_api_benchmark(
    name: str,
    *,
    config: ApiBenchmarkConfig,
    items: list[dict[str, tp.Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
    tracker: EvalTracker | None = None,
    http_transport: tp.Any | None = None,
) -> dict[str, tp.Any]:
    """Run a single OpenAI-API benchmark asynchronously with resumable JSONL checkpointing.

    Args:
        name: Canonical benchmark ID or alias from :data:`BENCHMARK_SPECS`.
        config: :class:`ApiBenchmarkConfig` specifying endpoint, sampling, and output paths.
        items: Optional pre-loaded list of benchmark items (skips dataset download when supplied).
        progress_callback: Optional callback invoked as completions arrive with
            ``(benchmark, completed, total, metrics_dict)``.
        tracker: Optional :class:`EvalTracker` receiving live progress and final scores.
        http_transport: Optional ``httpx.AsyncBaseTransport`` override for in-process testing.

    Returns:
        Summary dictionary containing ``avg_at_k``, ``maj_at_k``, ``pass_at_k``,
        ``pass_given_stop`` (``pass|stop``), ``trunc_pct``, ``agg_tok_per_s``,
        token counts, and timing metadata.
    """
    import httpx

    spec: BenchmarkSpec | None = get_benchmark_spec(name)
    canonical = spec.id if spec is not None else name
    resolved_k = int(config.k if config.k is not None else (spec.default_k if spec is not None else 1))
    resolved_max_tokens = int(
        config.max_tokens
        if config.max_tokens is not None
        else (spec.default_max_tokens if spec is not None and spec.default_max_tokens is not None else 32768)
    )
    resolved_temp = float(
        config.temperature if config.temperature is not None else (spec.default_temperature if spec is not None else 0.6)
    )
    resolved_top_p = float(
        config.top_p if config.top_p is not None else (spec.default_top_p if spec is not None else 0.95)
    )

    loaded_items = (
        list(items) if items is not None else load_benchmark_items(canonical, limit=config.limit, seed=config.seed)
    )
    if items is not None and config.limit is not None:
        loaded_items = loaded_items[: int(config.limit)]

    out_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else Path(tempfile.gettempdir()) / "easydel_api_benchmarks"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / f"{canonical}_raw.jsonl"
    out_jsonl = out_dir / f"{canonical}_records.jsonl"
    summary_json = out_dir / f"{canonical}_summary.json"

    if not config.overwrite and summary_json.exists():
        try:
            cached = json.loads(summary_json.read_text(encoding="utf-8"))
            if (
                int(cached.get("num_items", -1)) == len(loaded_items)
                and int(cached.get("k", -1)) == resolved_k
                and int(cached.get("max_tokens", -1)) == resolved_max_tokens
                and str(cached.get("model", "")) == str(config.model)
            ):
                logger.info("Resuming past already-completed benchmark %s (%s).", canonical, summary_json)
                if tracker is not None:
                    tracker.log_benchmark_result(canonical, cached)
                return cached
        except Exception:
            pass

    if config.overwrite and raw_jsonl.exists():
        raw_jsonl.unlink()

    by_item_sample: dict[tuple[int, int], dict[str, tp.Any]] = {}
    if raw_jsonl.exists():
        for line in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                fr = str(rec.get("finish_reason") or "")
                if _is_error_finish_reason(fr):
                    continue
                if not rec.get("content") and not rec.get("reasoning"):
                    continue
                by_item_sample[(int(rec["idx"]), int(rec["s"]))] = rec
            except Exception:
                continue

    pending = [(idx, s) for idx in range(len(loaded_items)) for s in range(resolved_k) if (idx, s) not in by_item_sample]
    total_samples = len(loaded_items) * resolved_k
    t0 = time.perf_counter()

    if by_item_sample:
        logger.info(
            "[bench:%s] Resumed %d/%d completions from %s (%d remaining).",
            canonical,
            len(by_item_sample),
            total_samples,
            raw_jsonl,
            len(pending),
        )

    base_url, endpoint_path = _normalize_openai_base_and_path(config.openai_url)
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    concurrency = max(1, int(config.concurrency))

    running_out_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in by_item_sample.values())
    running_truncated = sum(1 for r in by_item_sample.values() if str(r.get("finish_reason") or "") == "length")

    if pending:
        sem = asyncio.Semaphore(concurrency)
        timeout = httpx.Timeout(
            connect=float(config.connect_timeout_s),
            read=float(config.read_timeout_s),
            write=60.0,
            pool=60.0,
        )
        client_kwargs: dict[str, tp.Any] = {
            "base_url": base_url,
            "headers": headers,
            "timeout": timeout,
            "limits": httpx.Limits(
                max_connections=max(256, concurrency * 2),
                max_keepalive_connections=max(64, concurrency),
            ),
        }
        if http_transport is not None:
            client_kwargs["transport"] = http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:

            async def _tagged(idx: int, sample_idx: int) -> tuple[int, int, dict[str, tp.Any]]:
                res = await _query_one_streaming(
                    client,
                    sem,
                    endpoint_path=endpoint_path,
                    model=config.model,
                    prompt=str(loaded_items[idx]["prompt"]),
                    max_tokens=resolved_max_tokens,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    reasoning_effort=config.reasoning_effort,
                    enable_thinking=config.enable_thinking,
                    system_prompt=config.system_prompt,
                    max_retries=config.max_retries,
                )
                return idx, sample_idx, res

            tasks_futs = [asyncio.create_task(_tagged(idx, s)) for idx, s in pending]
            done = len(by_item_sample)
            step = max(1, min(20, total_samples // 12 or 1))
            with raw_jsonl.open("a", encoding="utf-8") as raw_fh:
                for coro in asyncio.as_completed(tasks_futs):
                    idx, sample_idx, res = await coro
                    rec = {"idx": idx, "s": sample_idx, **res}
                    by_item_sample[(idx, sample_idx)] = rec
                    raw_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_fh.flush()
                    done += 1
                    running_out_toks += int((res.get("usage") or {}).get("completion_tokens") or 0)
                    if str(res.get("finish_reason") or "") == "length":
                        running_truncated += 1
                    if done % step == 0 or done == total_samples:
                        elapsed_now = max(time.perf_counter() - t0, 1e-6)
                        live_metrics = {
                            "agg_tok_per_s": round(running_out_toks / elapsed_now, 1),
                            "trunc_pct": round(100.0 * running_truncated / max(1, done), 2),
                            "elapsed_s": round(elapsed_now, 1),
                        }
                        logger.info(
                            "[bench:%s] %d/%d completions (%.1fs, %.1f tok/s)",
                            canonical,
                            done,
                            total_samples,
                            elapsed_now,
                            live_metrics["agg_tok_per_s"],
                        )
                        _emit_progress(
                            canonical,
                            done,
                            total_samples,
                            live_metrics,
                            progress_callback=progress_callback,
                            tracker=tracker,
                        )

    # Grade all completions.
    grader = spec.grader if spec is not None else "math_expr"
    supports_maj = grader not in {"livecodebench", "evalplus", "ifeval"}

    avg_scores: list[float] = []
    inst_accs: list[float] = []
    pass_at_k_count = 0
    maj_correct = 0
    total_out_toks = 0
    stopped_samples = 0
    stopped_correct = 0
    truncated_samples = 0
    error_samples = 0
    records: list[dict[str, tp.Any]] = []

    for idx, item in enumerate(loaded_items):
        outs = [
            by_item_sample.get(
                (idx, s),
                {"content": "", "reasoning": "", "finish_reason": "failed", "usage": {}},
            )
            for s in range(resolved_k)
        ]
        preds: list[tp.Any] = []
        correct_flags: list[bool] = []
        for out in outs:
            total_out_toks += int((out.get("usage") or {}).get("completion_tokens") or 0)
            finish_reason = str(out.get("finish_reason") or "stop")
            if finish_reason == "length":
                truncated_samples += 1
            elif _is_error_finish_reason(finish_reason):
                error_samples += 1
            else:
                stopped_samples += 1

            full_text = str(out.get("content") or out.get("reasoning") or "")
            pred, ok, extra = grade_completion(
                canonical,
                full_text,
                item,
                code_timeout_s=float(config.code_timeout_s),
            )
            if "inst_level_acc" in extra:
                inst_accs.append(float(extra["inst_level_acc"]))
            if finish_reason != "length" and not _is_error_finish_reason(finish_reason) and ok:
                stopped_correct += 1
            preds.append(pred)
            correct_flags.append(bool(ok))

        avg_scores.append(sum(correct_flags) / max(1, len(correct_flags)))
        if any(correct_flags):
            pass_at_k_count += 1
        if supports_maj:
            non_none = [p for p in preds if p is not None]
            if non_none:
                maj_pred = collections.Counter(non_none).most_common(1)[0][0]
                if grader == "math_int":
                    if maj_pred == int(item["answer"]):
                        maj_correct += 1
                elif grader == "mcqa":
                    if str(maj_pred).strip().upper() == str(item["answer"]).strip().upper():
                        maj_correct += 1
                elif grader == "short_answer":
                    if grade_short_answer(str(maj_pred), item["answer"]):
                        maj_correct += 1
                else:
                    if grade_math_expr(str(maj_pred), item["answer"]):
                        maj_correct += 1

        records.append(
            {
                "id": item.get("id", f"{canonical}_{idx}"),
                "answer": item.get("answer"),
                "preds": preds,
                "correct": correct_flags,
                "finish_reasons": [out.get("finish_reason") for out in outs],
                "completion_tokens": [int((out.get("usage") or {}).get("completion_tokens") or 0) for out in outs],
            }
        )

    out_jsonl.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records),
        encoding="utf-8",
    )

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    n_items = len(loaded_items)
    summary: dict[str, tp.Any] = {
        "benchmark": canonical,
        "model": config.model,
        "num_items": n_items,
        "k": resolved_k,
        "max_tokens": resolved_max_tokens,
        "temperature": resolved_temp,
        "top_p": resolved_top_p,
        "reasoning_effort": config.reasoning_effort,
        "avg_at_k": round(sum(avg_scores) / max(1, len(avg_scores)), 4) if n_items else 0.0,
        "pass_at_k": round(pass_at_k_count / max(1, n_items), 4) if n_items else 0.0,
        "maj_at_k": round(maj_correct / max(1, n_items), 4) if (supports_maj and n_items) else None,
        "pass_given_stop": round(stopped_correct / stopped_samples, 4) if stopped_samples > 0 else None,
        "trunc_pct": round(100.0 * truncated_samples / max(1, total_samples), 2) if total_samples else 0.0,
        "error_pct": round(100.0 * error_samples / max(1, total_samples), 2) if total_samples else 0.0,
        "stopped_samples": stopped_samples,
        "truncated_samples": truncated_samples,
        "error_samples": error_samples,
        "total_samples": total_samples,
        "total_output_tokens": total_out_toks,
        "elapsed_s": round(elapsed_s, 2),
        "agg_tok_per_s": round(total_out_toks / elapsed_s, 1),
        "output_dir": str(out_dir),
    }
    if inst_accs:
        summary["inst_level_strict_acc"] = round(sum(inst_accs) / len(inst_accs), 4)

    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Finished API benchmark %s: %s", canonical, json.dumps(summary))
    if tracker is not None:
        tracker.log_benchmark_result(canonical, summary)
    return summary


def _run_coroutine_sync(coro: tp.Coroutine[tp.Any, tp.Any, tp.Any]) -> tp.Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_api_benchmarks(
    benchmarks: str | collections.abc.Sequence[str],
    *,
    config: ApiBenchmarkConfig,
    items_by_benchmark: collections.abc.Mapping[str, list[dict[str, tp.Any]]] | None = None,
    progress_callback: ProgressCallback | None = None,
    tracker: EvalTracker | None = None,
    http_transport: tp.Any | None = None,
) -> dict[str, tp.Any]:
    """Run one or more OpenAI-API benchmarks sequentially and write a combined summary.

    Args:
        benchmarks: Benchmark name or sequence of registered API benchmark IDs.
        config: :class:`ApiBenchmarkConfig` shared across the requested benchmarks.
        items_by_benchmark: Optional pre-loaded item lists keyed by benchmark ID.
        progress_callback: Optional live progress callback.
        tracker: Optional :class:`EvalTracker` receiving live updates.
        http_transport: Optional ``httpx.AsyncBaseTransport`` for hermetic testing.

    Returns:
        Dictionary of the form ``{"results": {bench_id: summary, ...}, "summaries": [...], "config": {...}}``.
    """
    bench_list = [benchmarks] if isinstance(benchmarks, str) else list(benchmarks)
    results_map: dict[str, dict[str, tp.Any]] = {}
    summaries: list[dict[str, tp.Any]] = []
    out_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else Path(tempfile.gettempdir()) / "easydel_api_benchmarks"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    async def _run_all() -> None:
        for bench in bench_list:
            spec = get_benchmark_spec(bench)
            canonical = spec.id if spec is not None else bench
            provided_items = None
            if items_by_benchmark is not None:
                provided_items = items_by_benchmark.get(bench) or items_by_benchmark.get(canonical)
            summary = await run_api_benchmark(
                canonical,
                config=config,
                items=provided_items,
                progress_callback=progress_callback,
                tracker=tracker,
                http_transport=http_transport,
            )
            results_map[canonical] = summary
            summaries.append(summary)
            (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    _run_coroutine_sync(_run_all())
    return {
        "results": results_map,
        "summaries": summaries,
        "config": {
            "openai_url": config.openai_url,
            "model": config.model,
            "k": config.k,
            "max_tokens": config.max_tokens,
            "reasoning_effort": config.reasoning_effort,
            "concurrency": config.concurrency,
            "output_dir": str(out_dir),
        },
    }


__all__ = (
    "ApiBenchmarkConfig",
    "ProgressCallback",
    "extract_last_boxed",
    "extract_math_answer",
    "extract_math_int",
    "extract_mcqa_letter",
    "extract_python_code",
    "extract_short_answer",
    "grade_completion",
    "grade_evalplus_code",
    "grade_ifeval",
    "grade_ifeval_instruction",
    "grade_livecodebench_code",
    "grade_math_expr",
    "grade_short_answer",
    "load_benchmark_items",
    "normalize_math_expr",
    "run_api_benchmark",
    "run_api_benchmarks",
)
