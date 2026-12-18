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

"""Async streaming OpenAI ``/v1/chat/completions`` evaluator for math, science, IFEval, and coding."""

from __future__ import annotations

import asyncio
import base64
import collections
import collections.abc
import concurrent.futures
import json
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

from ._math_utils import (
    _EXACT_ANSWER_RE,
    _GSM_HASH_RE,
    _THOUSANDS_RE,
    ProgressCallback,
    _safe_eval_math_float,
    emit_eval_progress,
    extract_last_boxed,
    extract_math_answer,
    extract_math_int,
    grade_math_expr,
    normalize_math_expr,
)
from .benchmark_registry import BenchmarkSpec, get_benchmark_spec

if tp.TYPE_CHECKING:
    from .eval_tracker import EvalTracker

logger = get_logger("ApiBenchmarks")

_ANSWER_LETTER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|correct\s+answer|answer)\s*(?:is|:)?\s*[\(\[\*\\]*(?:boxed\{)?\s*([A-J])\b",
    re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\b\w+\b")
_BULLET_RE = re.compile(r"^\s*(?:\*|-)\s+\S+", re.MULTILINE)
_HIGHLIGHT_RE = re.compile(r"\*[^*\n]+\*")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]\n]+\]")
_TITLE_RE = re.compile(r"<<[^<>\n]+>>")
_CONSTRAINED_RESPONSES = ("my answer is yes.", "my answer is no.", "my answer is maybe.")

_MATH_INT_SUFFIX = "\n\nSolve this problem step by step. Put your final integer answer inside \\boxed{}."
_MATH_EXPR_SUFFIX = "\n\nSolve this problem step by step. Put your final answer inside \\boxed{}."
_MATH_NUM_SUFFIX = "\n\nSolve this problem step by step. Put your final numerical answer inside \\boxed{}."
_SHORT_ANS_SUFFIX = "\n\nReason carefully and put your concise final answer inside \\boxed{}."


@dataclass(slots=True)
class ApiBenchmarkConfig:
    """Configuration for running OpenAI-API benchmarks."""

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


def extract_mcqa_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Extract a single multiple-choice option letter from a model completion."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed:
        match = re.search(rf"(?<![A-Z])([{valid_letters}])(?![A-Z])", normalize_math_expr(boxed).upper())
        if match:
            return match.group(1)
    matches = _ANSWER_LETTER_RE.findall(text)
    if matches and matches[-1].upper() in valid_letters:
        return matches[-1].upper()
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
        if line.strip():
            return line.strip()
    return None


def _clean_short(value: tp.Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().strip("*`\"'")).strip().rstrip(".").lower()


def grade_short_answer(pred: str | None, gold: str | collections.abc.Sequence[str]) -> bool:
    """Grade a short-answer response via normalized string match and math fallback."""
    if pred is None:
        return False
    gold_candidates = [gold] if isinstance(gold, str) else list(gold)
    clean_pred = _clean_short(pred)
    if not clean_pred:
        return False
    if any(clean_pred == _clean_short(c) for c in gold_candidates):
        return True
    return grade_math_expr(pred, gold_candidates)


def extract_python_code(text: str) -> str:
    """Extract the final fenced Python code block (or raw text if unfenced)."""
    blocks = _CODE_BLOCK_RE.findall(text or "")
    return blocks[-1].strip() if blocks else (text or "").strip()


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
    return actual == target if rel in {"equal to", "exactly", "=="} else actual >= target


def _rel(actual: int, kw: dict[str, tp.Any], val_k: str, rel_k: str = "relation", default: int = 1) -> bool:
    return _check_relation(actual, int(kw.get(val_k, default)), str(kw.get(rel_k, "at least")))


def _word_presence(lower: str, words: tp.Any, *, present: bool) -> bool:
    return all(
        (re.search(rf"\b{re.escape(str(w).lower())}\b", lower) is not None) is present
        for w in (words or [])
        if str(w).strip()
    )


def _ifeval_lang(stripped: str, kw: dict[str, tp.Any]) -> bool:
    target = str(kw.get("language", "en")).strip().lower()
    try:
        import langdetect  # type: ignore[import-not-found]

        det = str(langdetect.detect(stripped)).lower()
        return det == target or det.startswith(f"{target}-")
    except Exception:
        if not stripped:
            return False
        if target != "en":
            return True
        total_alpha = sum(ch.isalpha() for ch in stripped)
        return total_alpha > 0 and (sum(ch.isascii() and ch.isalpha() for ch in stripped) / total_alpha) >= 0.85


def _ifeval_json(s: str) -> bool:
    m = _JSON_BLOCK_RE.fullmatch(s)
    try:
        json.loads(m.group(1).strip() if m else s)
        return True
    except ValueError:
        return False


def _ifeval_nth_first_word(s: str, kw: dict[str, tp.Any]) -> bool:
    paras, nth = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()], int(kw.get("nth_paragraph", 1))
    if len(paras) != int(kw.get("num_paragraphs", 1)) or not (1 <= nth <= len(paras)):
        return False
    words = _WORD_RE.findall(paras[nth - 1])
    return bool(words) and words[0].lower() == str(kw.get("first_word", "")).strip().lower()


def _ifeval_postscript(t: str, kw: dict[str, tp.Any]) -> bool:
    esc = re.escape(str(kw.get("postscript_marker") or "P.S.").strip()).replace(r"\.", r"\.?\s*")
    return bool(re.search(rf"(?:^|\n)\s*{esc}", t, re.IGNORECASE))


def _ifeval_case(t: str, upper: bool) -> bool:
    letters = [ch for ch in t if ch.isalpha()]
    return bool(letters) and all(ch.isupper() if upper else ch.islower() for ch in letters)


_IFEVAL_CHECKS: dict[str, tp.Callable[[str, str, str, dict[str, tp.Any]], bool]] = {
    "punctuation:no_comma": lambda t, s, lo, kw: "," not in t,
    "detectable_format:number_highlighted_sections": lambda t, s, lo, kw: (
        len(_HIGHLIGHT_RE.findall(t)) >= int(kw.get("num_highlights", 1))
    ),
    "detectable_format:multiple_sections": lambda t, s, lo, kw: (
        len(re.findall(rf"\b{re.escape(str(kw.get('section_spliter') or 'SECTION').strip())}\s+\d+", t, re.IGNORECASE))
        >= int(kw.get("num_sections", 1))
    ),
    "detectable_format:json_format": lambda t, s, lo, kw: _ifeval_json(s),
    "detectable_format:title": lambda t, s, lo, kw: bool(_TITLE_RE.search(t)),
    "detectable_format:number_bullet_lists": lambda t, s, lo, kw: (
        len(_BULLET_RE.findall(t)) == int(kw.get("num_bullets", 1))
    ),
    "detectable_format:constrained_response": lambda t, s, lo, kw: any(o in lo for o in _CONSTRAINED_RESPONSES),
    "detectable_content:number_placeholders": lambda t, s, lo, kw: (
        len(_PLACEHOLDER_RE.findall(t)) >= int(kw.get("num_placeholders", 1))
    ),
    "detectable_content:postscript": lambda t, s, lo, kw: _ifeval_postscript(t, kw),
    "length_constraints:number_words": lambda t, s, lo, kw: _rel(len(_WORD_RE.findall(t)), kw, "num_words", default=0),
    "length_constraints:number_sentences": lambda t, s, lo, kw: _rel(
        len([p for p in _SENTENCE_SPLIT_RE.split(s) if p.strip()]) if s else 0, kw, "num_sentences", default=0
    ),
    "length_constraints:number_paragraphs": lambda t, s, lo, kw: (
        len([p for p in re.split(r"\s*\*\*\*\s*", s) if p.strip()]) == int(kw.get("num_paragraphs", 1))
    ),
    "length_constraints:nth_paragraph_first_word": lambda t, s, lo, kw: _ifeval_nth_first_word(s, kw),
    "keywords:existence": lambda t, s, lo, kw: _word_presence(lo, kw.get("keywords"), present=True),
    "keywords:frequency": lambda t, s, lo, kw: (
        bool(w := str(kw.get("keyword", "")).strip().lower())
        and _rel(len(re.findall(rf"\b{re.escape(w)}\b", lo)), kw, "frequency")
    ),
    "keywords:forbidden_words": lambda t, s, lo, kw: _word_presence(lo, kw.get("forbidden_words"), present=False),
    "keywords:letter_frequency": lambda t, s, lo, kw: (
        len(ch := str(kw.get("letter", "")).strip().lower()) == 1
        and _rel(lo.count(ch), kw, "let_frequency", "let_relation")
    ),
    "change_case:english_capital": lambda t, s, lo, kw: _ifeval_case(t, True),
    "change_case:english_lowercase": lambda t, s, lo, kw: _ifeval_case(t, False),
    "change_case:capital_word_frequency": lambda t, s, lo, kw: _rel(
        sum(any(c.isalpha() for c in w) and w.isupper() for w in _WORD_RE.findall(t)),
        kw,
        "capital_frequency",
        "capital_relation",
    ),
    "startend:end_checker": lambda t, s, lo, kw: (
        bool(p := str(kw.get("end_phrase", "")).strip().lower()) and s.lower().rstrip("\"' ").endswith(p.rstrip("\"' "))
    ),
    "startend:quotation": lambda t, s, lo, kw: len(s) >= 2 and s.startswith('"') and s.endswith('"'),
    "combination:repeat_prompt": lambda t, s, lo, kw: (
        bool(r := str(kw.get("prompt_to_repeat", "")).strip().lower()) and s.lower().startswith(r)
    ),
    "combination:two_responses": lambda t, s, lo, kw: (
        len(ps := [p.strip() for p in s.split("******") if p.strip()]) == 2 and ps[0].lower() != ps[1].lower()
    ),
    "language:response_language": lambda t, s, lo, kw: _ifeval_lang(s, kw),
}


def grade_ifeval_instruction(response: str, instruction_id: str, kwargs: collections.abc.Mapping[str, tp.Any]) -> bool:
    """Programmatically verify a single Google IFEval constraint."""
    fn = _IFEVAL_CHECKS.get(instruction_id)
    if fn is None:
        logger.debug("Unrecognized IFEval instruction_id %r; marking False.", instruction_id)
        return False
    t = response or ""
    return fn(t, t.strip(), t.lower(), {k: v for k, v in (kwargs or {}).items() if v is not None})


def grade_ifeval(response: str, item: collections.abc.Mapping[str, tp.Any]) -> tuple[bool, float, list[bool]]:
    """Grade an IFEval item, returning ``(strict_prompt_ok, inst_level_acc, per_inst_flags)``."""
    inst_ids = list(item.get("instruction_id_list") or [])
    kw_list = list(item.get("kwargs") or [])
    if not inst_ids:
        return False, 0.0, []
    flags = [
        grade_ifeval_instruction(
            response,
            str(inst_id),
            kw_list[idx] if idx < len(kw_list) and isinstance(kw_list[idx], collections.abc.Mapping) else {},
        )
        for idx, inst_id in enumerate(inst_ids)
    ]
    return all(flags), sum(flags) / len(flags), flags


# ---------------------------------------------------------------------------
# Isolated subprocess code execution graders (LiveCodeBench & EvalPlus)
# ---------------------------------------------------------------------------


def _run_python_script(
    script: str, *, cwd: str, stdin: str | None = None, timeout_s: float = 6.0
) -> subprocess.CompletedProcess[str] | None:
    sol_path = Path(cwd) / "solution.py"
    sol_path.write_text(script, encoding="utf-8")
    try:
        return subprocess.run(
            [sys.executable, str(sol_path)],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=cwd,
            check=False,
        )
    except Exception:
        return None


def grade_livecodebench_code(code: str, item: collections.abc.Mapping[str, tp.Any], *, timeout_s: float = 6.0) -> bool:
    """Execute generated Python code in an isolated temp directory against LiveCodeBench tests."""
    tests = item.get("tests") or []
    if not code.strip() or not tests:
        return False
    starter = str(item.get("starter_code") or "").strip()
    fn_name = (item.get("metadata") or {}).get("func_name")

    with tempfile.TemporaryDirectory(prefix="easydel_lcb_") as td:
        if starter and fn_name:
            harness = (
                "import json, sys, math, heapq, bisect, itertools, functools\n"
                "from typing import *\nfrom collections import *\n"
                f"{code}\n\ntests = json.loads(sys.stdin.read())\n"
                "sol = Solution() if 'Solution' in globals() else None\n"
                f"fn = getattr(sol, {fn_name!r}) if sol is not None and hasattr(sol, {fn_name!r}) else globals().get({fn_name!r})\n"
                "assert fn is not None, 'function not found'\n"
                "for t in tests:\n"
                "    args = [json.loads(x) for x in t['input'].splitlines() if x.strip() != '']\n"
                "    if fn(*args) != json.loads(t['output']): sys.exit(1)\n"
            )
            res = _run_python_script(
                harness, cwd=td, stdin=json.dumps(tests), timeout_s=max(timeout_s, len(tests) * 0.5)
            )
            return res is not None and res.returncode == 0

        for test_case in tests:
            res = _run_python_script(code, cwd=td, stdin=str(test_case.get("input", "")), timeout_s=timeout_s)
            if res is None or res.returncode != 0:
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
    test_list = item.get("test_list") or []
    test_script = str(item.get("test") or "")
    if not test_script.strip() and not test_list:
        return False

    parts = [str(imp) for imp in (item.get("test_imports") or []) if str(imp).strip()]
    if entry_point and starter_prompt:
        if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, re.MULTILINE):
            imports = [line for line in starter_prompt.splitlines() if line.lstrip().startswith(("import ", "from "))]
            if imports:
                parts.append("\n".join(imports))
            parts.append(code)
        else:
            parts.append(starter_prompt.rstrip() + "\n" + code)
    else:
        parts.append(code)

    if test_script.strip():
        parts.append(test_script)
        if entry_point and re.search(r"^\s*def\s+check\s*\(", test_script, re.MULTILINE):
            parts.append(f"check({entry_point})")
    parts.extend(str(assertion) for assertion in test_list if str(assertion).strip())

    with tempfile.TemporaryDirectory(prefix="easydel_evalplus_") as td:
        res = _run_python_script("\n\n".join(p for p in parts if p.strip()) + "\n", cwd=td, timeout_s=timeout_s)
        return res is not None and res.returncode == 0


def grade_completion(
    benchmark: str,
    text: str,
    item: collections.abc.Mapping[str, tp.Any],
    *,
    code_timeout_s: float = 6.0,
) -> tuple[tp.Any, bool, dict[str, tp.Any]]:
    """Grade a single completion text according to the benchmark's registered grader."""
    spec = get_benchmark_spec(benchmark)
    grader = spec.grader if spec is not None else str(item.get("grader") or "math_expr")

    if grader == "math_int":
        pred_int = extract_math_int(text)
        return pred_int, pred_int is not None and pred_int == int(item["answer"]), {}
    if grader == "math_expr":
        pred_expr = extract_math_answer(text)
        ok = grade_math_expr(pred_expr, item["answer"])
        return (normalize_math_expr(pred_expr) if pred_expr is not None else None) or pred_expr, ok, {}
    if grader == "mcqa":
        valid_letters = "ABCDEFGHIJ"[: max(2, min(10, int(item.get("num_options") or 10)))]
        pred_let = extract_mcqa_letter(text, valid_letters=valid_letters)
        return pred_let, pred_let is not None and pred_let == str(item["answer"]).strip().upper(), {}
    if grader == "short_answer":
        pred_str = extract_short_answer(text)
        return pred_str, grade_short_answer(pred_str, item["answer"]), {}
    if grader == "ifeval":
        strict_ok, inst_acc, flags = grade_ifeval(text, item)
        return f"ifeval_{sum(flags)}/{len(flags)}", strict_ok, {"inst_level_acc": inst_acc, "inst_flags": flags}
    if grader in {"livecodebench", "evalplus"}:
        code = extract_python_code(text)
        fn = grade_livecodebench_code if grader == "livecodebench" else grade_evalplus_code
        return f"code_{len(code)}B", fn(code, item, timeout_s=code_timeout_s), {}
    return None, False, {}


def _grade_majority_prediction(grader: str, maj_pred: tp.Any, gold: tp.Any) -> bool:
    if grader == "math_int":
        return maj_pred == int(gold)
    if grader == "mcqa":
        return str(maj_pred).strip().upper() == str(gold).strip().upper()
    if grader == "short_answer":
        return grade_short_answer(str(maj_pred), gold)
    return grade_math_expr(str(maj_pred), gold)


# ---------------------------------------------------------------------------
# Declarative HF dataset specs & custom loaders for registered API benchmarks
# ---------------------------------------------------------------------------


def _parse_int_answer(raw: tp.Any) -> int:
    match = re.search(r"-?\d+", _THOUSANDS_RE.sub("", str(raw).strip()))
    if not match:
        raise ValueError(f"Could not parse integer answer from {raw!r}")
    return int(match.group(0))


def _decode_lcb_private_tests(raw: str) -> list[dict[str, tp.Any]]:
    if not raw:
        return []
    for decoder in (
        lambda s: json.loads(s),
        lambda s: json.loads(pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8"))))),
    ):
        try:
            parsed = decoder(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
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


@dataclass(frozen=True, slots=True)
class _HFDatasetSpec:
    dataset: str
    split: str
    subsets: tuple[str | None, ...] = (None,)
    id_prefix: str = ""
    id_keys: tuple[str, ...] = ("id",)
    id_raw: bool = False
    prompt_keys: tuple[str, ...] = ("question",)
    prompt_suffix: str = _MATH_EXPR_SUFFIX
    ans_key: str = "answer"
    ans_kind: str = "str"
    extra_keys: tuple[str, ...] = ()
    mcqa: bool = False
    skip_if_key: str | None = None
    custom_builder: tp.Callable[[dict[str, tp.Any], int, str | None], dict[str, tp.Any] | None] | None = None


def _build_humaneval_row(row: dict[str, tp.Any], idx: int, _subset: str | None) -> dict[str, tp.Any]:
    starter = str(row["prompt"])
    return {
        "id": str(row.get("task_id") or f"humaneval_plus_{idx}"),
        "benchmark": "humaneval_plus",
        "entry_point": str(row["entry_point"]),
        "starter_code": starter,
        "test": str(row["test"]),
        "prompt": (
            "Complete the following Python function so it passes all test cases. "
            f"Return the complete Python solution inside a single ```python ... ``` code block.\n\n```python\n{starter}\n```"
        ),
    }


def _build_mbpp_row(row: dict[str, tp.Any], idx: int, _subset: str | None) -> dict[str, tp.Any]:
    test_list = list(row.get("test_list") or [])
    sample_tests = "\n".join(test_list[:3])
    body = str(row.get("prompt") or row.get("text") or "").strip()
    extra = f"\n\nExample assertions:\n```python\n{sample_tests}\n```" if sample_tests else ""
    return {
        "id": f"mbpp_plus_{row.get('task_id', idx)}",
        "benchmark": "mbpp_plus",
        "test_imports": list(row.get("test_imports") or []),
        "test_list": test_list,
        "test": str(row.get("test") or ""),
        "prompt": f"{body}{extra}\n\nWrite a complete Python 3 solution inside a single ```python ... ``` code block.",
    }


def _build_ifeval_row(row: dict[str, tp.Any], idx: int, _subset: str | None) -> dict[str, tp.Any]:
    return {
        "id": f"ifeval_{row.get('key', idx)}",
        "benchmark": "ifeval",
        "prompt": str(row["prompt"]),
        "instruction_id_list": list(row.get("instruction_id_list") or []),
        "kwargs": list(row.get("kwargs") or []),
    }


def _hf(
    ds: str,
    split: str,
    pfx: str = "",
    *,
    sub: tuple[str | None, ...] = (None,),
    ik: tuple[str, ...] = ("id",),
    pk: tuple[str, ...] = ("question",),
    sfx: str = _MATH_EXPR_SUFFIX,
    ak: str = "answer",
    kind: str = "str",
    ex: tuple[str, ...] = (),
    raw: bool = False,
    mcqa: bool = False,
    skip: str | None = None,
    fn: tp.Callable[[dict[str, tp.Any], int, str | None], dict[str, tp.Any] | None] | None = None,
) -> _HFDatasetSpec:
    return _HFDatasetSpec(ds, split, sub, pfx, ik, raw, pk, sfx, ak, kind, ex, mcqa, skip, fn)


_HF_DATASET_SPECS: dict[str, _HFDatasetSpec] = {
    "aime24": _hf("HuggingFaceH4/aime_2024", "train", "aime24", pk=("problem",), sfx=_MATH_INT_SUFFIX, kind="int"),
    "aime25": _hf("opencompass/AIME2025", "test", sub=("AIME2025-I", "AIME2025-II"), sfx=_MATH_INT_SUFFIX, kind="int"),
    "amc23": _hf("math-ai/amc23", "test", "amc23"),
    "math500": _hf(
        "HuggingFaceH4/MATH-500",
        "test",
        "math500",
        ik=("unique_id",),
        pk=("problem",),
        ex=("subject", "level"),
        raw=True,
    ),
    "hmmt_feb25": _hf(
        "MathArena/hmmt_feb_2025", "train", "hmmt_feb25", ik=("problem_idx", "id"), pk=("problem", "question")
    ),
    "olympiadbench_math": _hf(
        "Hothan/OlympiadBench",
        "train",
        "olympiadbench",
        sub=("OE_TO_maths_en_COMP",),
        ak="final_answer",
        kind="list_or_str",
        ex=("subfield",),
    ),
    "gsm8k_cot": _hf("openai/gsm8k", "test", "gsm8k_cot", sub=("main",), ik=(), sfx=_MATH_NUM_SUFFIX, kind="gsm8k"),
    "mmlu_pro": _hf(
        "TIGER-Lab/MMLU-Pro", "test", "mmlu_pro", ik=("question_id",), kind="upper", ex=("category",), mcqa=True
    ),
    "supergpqa": _hf(
        "m-a-p/SuperGPQA",
        "train",
        "supergpqa",
        ik=("uuid",),
        ak="answer_letter",
        kind="upper",
        ex=("discipline", "difficulty"),
        mcqa=True,
    ),
    "hle_text": _hf("cais/hle", "test", "hle", sfx=_SHORT_ANS_SUFFIX, ex=("category", "answer_type"), skip="image"),
    "ifeval": _hf("google/IFEval", "train", fn=_build_ifeval_row),
    "humaneval_plus": _hf("evalplus/humanevalplus", "test", fn=_build_humaneval_row),
    "mbpp_plus": _hf("evalplus/mbppplus", "test", fn=_build_mbpp_row),
}


def _build_hf_row(
    bench: str, spec: _HFDatasetSpec, row: dict[str, tp.Any], idx: int, subset: str | None
) -> dict[str, tp.Any] | None:
    if spec.custom_builder is not None:
        return spec.custom_builder(row, idx, subset)
    if spec.skip_if_key and row.get(spec.skip_if_key):
        return None
    if not spec.id_prefix and subset:
        item_id = f"{subset}_{idx + 1}"
    else:
        raw_id = next((row[k] for k in spec.id_keys if row.get(k) is not None and row.get(k) != ""), None)
        item_id = (
            str(raw_id)
            if (spec.id_raw and raw_id is not None)
            else f"{spec.id_prefix}_{idx if raw_id is None else raw_id}"
        )
    body = next((row[k] for k in spec.prompt_keys if row.get(k)), "")
    item: dict[str, tp.Any] = {"id": item_id, "benchmark": bench, **{k: row.get(k, "") for k in spec.extra_keys}}
    if spec.mcqa:
        prompt, num_opts = _format_mcqa_prompt(str(body), row["options"])
        item["prompt"], item["num_options"] = prompt, num_opts
    else:
        item["prompt"] = f"{body}{spec.prompt_suffix}"
    ans_parsers: dict[str, tp.Callable[[tp.Any], tp.Any]] = {
        "int": _parse_int_answer,
        "upper": lambda v: str(v).strip().upper(),
        "gsm8k": lambda v: (_GSM_HASH_RE.findall(str(v)) or [str(v)])[-1].strip(),
        "list_or_str": lambda v: (
            [str(a).strip() for a in v if str(a).strip()] if isinstance(v, list) else str(v or "").strip()
        ),
    }
    raw_ans = row.get(spec.ans_key)
    item["answer"] = ans_parsers.get(spec.ans_kind, lambda v: str(v).strip())(raw_ans)
    return item


def _load_hf_benchmark(bench: str, spec: _HFDatasetSpec, *, limit: int | None = None) -> list[dict[str, tp.Any]]:
    if limit is not None and int(limit) <= 0:
        return []
    from datasets import load_dataset

    items: list[dict[str, tp.Any]] = []
    for subset in spec.subsets:
        ds = (
            load_dataset(spec.dataset, subset, split=spec.split)
            if subset
            else load_dataset(spec.dataset, split=spec.split)
        )
        for idx, row in enumerate(ds):
            if (built := _build_hf_row(bench, spec, row, idx, subset)) is not None:
                items.append(built)
                if limit is not None and len(items) >= int(limit):
                    return items
    return items


def _load_gpqa_diamond(*, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    if limit is not None and int(limit) <= 0:
        return []
    from datasets import load_dataset

    items: list[dict[str, tp.Any]] = []
    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        rng = random.Random(seed)
        for idx, row in enumerate(ds):
            correct = str(row["Correct Answer"]).strip()
            choices = [correct, *(str(row[f"Incorrect Answer {n}"]).strip() for n in (1, 2, 3))]
            rng.shuffle(choices)
            prompt, num_opts = _format_mcqa_prompt(str(row["Question"]).strip(), choices)
            items.append(
                {
                    "id": f"gpqa_diamond_{row.get('Record ID', idx)}",
                    "benchmark": "gpqa_diamond",
                    "domain": row.get("High-level domain", ""),
                    "prompt": prompt,
                    "answer": "ABCD"[choices.index(correct)],
                    "num_options": num_opts,
                }
            )
            if limit is not None and len(items) >= int(limit):
                break
        return items
    except Exception as primary_exc:
        logger.warning(
            "Unable to load gated Idavidrein/gpqa (%s); falling back to hendrydong/gpqa_diamond_mc.", primary_exc
        )

    ds = load_dataset("hendrydong/gpqa_diamond_mc", split="test")
    for idx, row in enumerate(ds):
        sol = str(row["solution"])
        boxed = extract_last_boxed(sol) or sol
        match = re.search(r"([A-D])", boxed.upper())
        items.append(
            {
                "id": f"gpqa_diamond_{idx}",
                "benchmark": "gpqa_diamond",
                "domain": row.get("domain", ""),
                "prompt": str(row["problem"]),
                "answer": match.group(1) if match else boxed.strip().upper()[:1],
                "num_options": 4,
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
    if limit is not None and int(limit) <= 0:
        return []
    from huggingface_hub import hf_hub_download

    items: list[dict[str, tp.Any]] = []
    for fname in files or ["test5.jsonl", "test6.jsonl"]:
        path = hf_hub_download("livecodebench/code_generation_lite", filename=fname, repo_type="dataset")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            starter = str(row.get("starter_code") or "")
            instr = (
                "Complete the following Python starter code so it passes all test cases. "
                f"Return ONLY the complete Python solution inside a single ```python ... ``` code block.\n\n```python\n{starter}\n```"
                if starter.strip()
                else "Write a complete standalone Python 3 program that reads from standard input (`sys.stdin`) "
                "and writes to standard output. Return the final solution inside a single ```python ... ``` code block."
            )
            items.append(
                {
                    "id": f"lcb_{row.get('question_id', len(items))}",
                    "benchmark": benchmark_name,
                    "difficulty": row.get("difficulty", ""),
                    "contest_date": row.get("contest_date", ""),
                    "prompt": f"{row['question_content']}\n\n{instr}",
                    "starter_code": starter,
                    "metadata": json.loads(row.get("metadata") or "{}"),
                    "tests": json.loads(row.get("public_test_cases") or "[]")
                    + _decode_lcb_private_tests(row.get("private_test_cases") or ""),
                }
            )
            if limit is not None and len(items) >= int(limit):
                return items
    return items


_CUSTOM_LOADERS: dict[str, tp.Callable[..., list[dict[str, tp.Any]]]] = {
    "gpqa_diamond": _load_gpqa_diamond,
    "livecodebench": _load_livecodebench,
    "lcb_v6": lambda *, limit=None, seed=42: _load_livecodebench(
        files=["test6.jsonl"], benchmark_name="lcb_v6", limit=limit, seed=seed
    ),
}


def load_benchmark_items(name: str, *, limit: int | None = None, seed: int = 42) -> list[dict[str, tp.Any]]:
    """Load official evaluation items for a registered API benchmark."""
    spec = get_benchmark_spec(name)
    canonical = spec.id if spec is not None else name
    if canonical in _HF_DATASET_SPECS:
        return _load_hf_benchmark(canonical, _HF_DATASET_SPECS[canonical], limit=limit)
    loader = _CUSTOM_LOADERS.get(canonical)
    if loader is not None:
        return loader(limit=limit, seed=seed)
    supported = ", ".join(sorted({*_HF_DATASET_SPECS, *_CUSTOM_LOADERS}))
    raise ValueError(f"Unsupported API benchmark {name!r}. Supported: {supported}")


# ---------------------------------------------------------------------------
# Async streaming OpenAI /v1/chat/completions client & benchmark runner
# ---------------------------------------------------------------------------


def _normalize_openai_base_and_path(openai_url: str) -> tuple[str, str]:
    cleaned = openai_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned[: -len("/chat/completions")], "/chat/completions"
    return (cleaned, "/chat/completions") if cleaned.endswith("/v1") else (cleaned, "/v1/chat/completions")


def _err_res(reason: str) -> dict[str, tp.Any]:
    return {"content": "", "reasoning": "", "finish_reason": reason, "usage": {}}


def _consume_choice(
    payload: dict[str, tp.Any], field: str, content: list[str], reasoning: list[str]
) -> tuple[str | None, dict[str, tp.Any] | None]:
    usage = payload["usage"] if isinstance(payload.get("usage"), dict) else None
    choices = payload.get("choices") or []
    if not choices:
        return None, usage
    c0 = choices[0]
    body = c0.get(field) or {}
    if r_text := (body.get("reasoning_content") or body.get("reasoning")):
        reasoning.append(str(r_text))
    if body.get("content"):
        content.append(str(body["content"]))
    return (str(c0["finish_reason"]) if c0.get("finish_reason") else None), usage


async def _query_one_streaming(
    client: tp.Any,
    sem: asyncio.Semaphore,
    endpoint_path: str,
    prompt: str,
    config: ApiBenchmarkConfig,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict[str, tp.Any]:
    messages = [{"role": "system", "content": config.system_prompt}] if config.system_prompt else []
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, tp.Any] = {
        "model": config.model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ctk: dict[str, tp.Any] = {}
    if config.reasoning_effort is not None and (effort := str(config.reasoning_effort).strip().lower()):
        ctk["enable_thinking"] = (effort != "none") if config.enable_thinking is None else bool(config.enable_thinking)
        if effort != "none":
            ctk["reasoning_effort"] = effort
    elif config.enable_thinking is not None:
        ctk["enable_thinking"] = bool(config.enable_thinking)
    if ctk:
        payload["chat_template_kwargs"] = ctk

    attempts = max(1, int(config.max_retries))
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
                        return _err_res(f"error:http_{response.status_code}")

                    if "application/json" in str(response.headers.get("content-type") or "").lower():
                        raw_json = json.loads((await response.aread()).decode("utf-8"))
                        fr, u = _consume_choice(raw_json, "message", content_parts, reasoning_parts)
                        finish_reason, usage = fr or "stop", u or {}
                    else:
                        async for line in response.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            try:
                                fr, u = _consume_choice(json.loads(raw), "delta", content_parts, reasoning_parts)
                            except json.JSONDecodeError:
                                continue
                            usage, finish_reason = u if u is not None else usage, fr or finish_reason
                return {
                    "content": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                    "finish_reason": finish_reason or "stop",
                    "usage": usage,
                }
            except Exception as exc:
                if attempt + 1 >= attempts:
                    return _err_res(f"error:{type(exc).__name__}:{exc}")
                await asyncio.sleep(min(10.0, 1.5 * (attempt + 1)))
    return _err_res("failed")


def _is_error_finish_reason(finish_reason: str) -> bool:
    return finish_reason.startswith("error:") or finish_reason == "failed"


def _resolve_out_dir(output_dir: str | Path | None) -> Path:
    out = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "easydel_api_benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_resumed_samples(raw_jsonl: Path) -> dict[tuple[int, int], dict[str, tp.Any]]:
    samples: dict[tuple[int, int], dict[str, tp.Any]] = {}
    if not raw_jsonl.exists():
        return samples
    for line in raw_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not _is_error_finish_reason(str(rec.get("finish_reason") or "")) and (
                rec.get("content") or rec.get("reasoning")
            ):
                samples[(int(rec["idx"]), int(rec["s"]))] = rec
        except Exception:
            continue
    return samples


async def run_api_benchmark(
    name: str,
    *,
    config: ApiBenchmarkConfig,
    items: list[dict[str, tp.Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
    tracker: EvalTracker | None = None,
    http_transport: tp.Any | None = None,
) -> dict[str, tp.Any]:
    """Run a single OpenAI-API benchmark asynchronously with resumable JSONL checkpointing."""
    import httpx

    spec: BenchmarkSpec | None = get_benchmark_spec(name)
    canon = spec.id if spec is not None else name
    k = int(config.k if config.k is not None else (spec.default_k if spec else 1))
    max_toks = int(
        config.max_tokens
        if config.max_tokens is not None
        else (spec.default_max_tokens if spec and spec.default_max_tokens is not None else 32768)
    )
    temp = float(config.temperature if config.temperature is not None else (spec.default_temperature if spec else 0.6))
    top_p = float(config.top_p if config.top_p is not None else (spec.default_top_p if spec else 0.95))

    rows = list(items) if items is not None else load_benchmark_items(canon, limit=config.limit, seed=config.seed)
    if items is not None and config.limit is not None:
        rows = rows[: int(config.limit)]

    out_dir = _resolve_out_dir(config.output_dir)
    raw_jsonl, out_jsonl, summary_json = (
        out_dir / f"{canon}_{s}" for s in ("raw.jsonl", "records.jsonl", "summary.json")
    )

    if not config.overwrite and summary_json.exists():
        try:
            cached = json.loads(summary_json.read_text(encoding="utf-8"))
            if (
                int(cached.get("num_items", -1)),
                int(cached.get("k", -1)),
                int(cached.get("max_tokens", -1)),
                str(cached.get("model", "")),
            ) == (len(rows), k, max_toks, str(config.model)):
                logger.info("Resuming past already-completed benchmark %s (%s).", canon, summary_json)
                if tracker is not None:
                    tracker.log_benchmark_result(canon, cached)
                return cached
        except Exception:
            pass

    if config.overwrite and raw_jsonl.exists():
        raw_jsonl.unlink()

    done_map = _load_resumed_samples(raw_jsonl)
    pending = [(i, s) for i in range(len(rows)) for s in range(k) if (i, s) not in done_map]
    total_samples, t0 = len(rows) * k, time.perf_counter()
    if done_map:
        logger.info(
            "[bench:%s] Resumed %d/%d completions from %s (%d remaining).",
            canon,
            len(done_map),
            total_samples,
            raw_jsonl,
            len(pending),
        )

    base_url, endpoint_path = _normalize_openai_base_and_path(config.openai_url)
    conc = max(1, int(config.concurrency))
    out_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in done_map.values())
    trunc = sum(str(r.get("finish_reason") or "") == "length" for r in done_map.values())

    if pending:
        sem = asyncio.Semaphore(conc)
        client_kw: dict[str, tp.Any] = {
            "base_url": base_url,
            "headers": {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {},
            "timeout": httpx.Timeout(
                connect=float(config.connect_timeout_s), read=float(config.read_timeout_s), write=60.0, pool=60.0
            ),
            "limits": httpx.Limits(max_connections=max(256, conc * 2), max_keepalive_connections=max(64, conc)),
            **({"transport": http_transport} if http_transport is not None else {}),
        }
        async with httpx.AsyncClient(**client_kw) as client:

            async def _tagged(i: int, s: int) -> tuple[int, int, dict[str, tp.Any]]:
                res = await _query_one_streaming(
                    client,
                    sem,
                    endpoint_path,
                    str(rows[i]["prompt"]),
                    config,
                    max_tokens=max_toks,
                    temperature=temp,
                    top_p=top_p,
                )
                return i, s, res

            futs = [asyncio.create_task(_tagged(i, s)) for i, s in pending]
            done, step = len(done_map), max(1, min(20, total_samples // 12 or 1))
            with raw_jsonl.open("a", encoding="utf-8") as fh:
                for coro in asyncio.as_completed(futs):
                    i, s, res = await coro
                    rec = done_map[(i, s)] = {"idx": i, "s": s, **res}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    out_toks += int((res.get("usage") or {}).get("completion_tokens") or 0)
                    trunc += str(res.get("finish_reason") or "") == "length"
                    if done % step == 0 or done == total_samples:
                        dt = max(time.perf_counter() - t0, 1e-6)
                        live = {
                            "agg_tok_per_s": round(out_toks / dt, 1),
                            "trunc_pct": round(100.0 * trunc / max(1, done), 2),
                            "elapsed_s": round(dt, 1),
                        }
                        logger.info(
                            "[bench:%s] %d/%d completions (%.1fs, %.1f tok/s)",
                            canon,
                            done,
                            total_samples,
                            dt,
                            live["agg_tok_per_s"],
                        )
                        emit_eval_progress(
                            canon,
                            done,
                            total_samples,
                            live,
                            progress_callback=progress_callback,
                            tracker=tracker,
                            logger=logger,
                        )

    grader = spec.grader if spec is not None else "math_expr"
    supports_maj = grader not in {"livecodebench", "evalplus", "ifeval"}
    avg_scores: list[float] = []
    inst_accs: list[float] = []
    pass_k = maj_ok = total_out_toks = stopped = stopped_ok = truncated = errors = 0
    records: list[dict[str, tp.Any]] = []
    default_out = _err_res("failed")

    for i, item in enumerate(rows):
        outs = [done_map.get((i, s), default_out) for s in range(k)]
        preds, flags = [], []
        for out in outs:
            total_out_toks += int((out.get("usage") or {}).get("completion_tokens") or 0)
            fr = str(out.get("finish_reason") or "stop")
            if fr == "length":
                truncated += 1
            elif _is_error_finish_reason(fr):
                errors += 1
            else:
                stopped += 1
            pred, ok, extra = grade_completion(
                canon,
                str(out.get("content") or out.get("reasoning") or ""),
                item,
                code_timeout_s=float(config.code_timeout_s),
            )
            if "inst_level_acc" in extra:
                inst_accs.append(float(extra["inst_level_acc"]))
            if fr != "length" and not _is_error_finish_reason(fr) and ok:
                stopped_ok += 1
            preds.append(pred)
            flags.append(bool(ok))

        avg_scores.append(sum(flags) / max(1, len(flags)))
        pass_k += any(flags)
        if supports_maj and (non_none := [p for p in preds if p is not None]):
            maj_ok += _grade_majority_prediction(
                grader, collections.Counter(non_none).most_common(1)[0][0], item["answer"]
            )
        records.append(
            {
                "id": item.get("id", f"{canon}_{i}"),
                "answer": item.get("answer"),
                "preds": preds,
                "correct": flags,
                "finish_reasons": [o.get("finish_reason") for o in outs],
                "completion_tokens": [int((o.get("usage") or {}).get("completion_tokens") or 0) for o in outs],
            }
        )

    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    dt, n_items = max(time.perf_counter() - t0, 1e-6), len(rows)
    summary: dict[str, tp.Any] = {
        "benchmark": canon,
        "model": config.model,
        "num_items": n_items,
        "k": k,
        "max_tokens": max_toks,
        "temperature": temp,
        "top_p": top_p,
        "reasoning_effort": config.reasoning_effort,
        "avg_at_k": round(sum(avg_scores) / max(1, len(avg_scores)), 4) if n_items else 0.0,
        "pass_at_k": round(pass_k / max(1, n_items), 4) if n_items else 0.0,
        "maj_at_k": round(maj_ok / max(1, n_items), 4) if (supports_maj and n_items) else None,
        "pass_given_stop": round(stopped_ok / stopped, 4) if stopped > 0 else None,
        "trunc_pct": round(100.0 * truncated / max(1, total_samples), 2) if total_samples else 0.0,
        "error_pct": round(100.0 * errors / max(1, total_samples), 2) if total_samples else 0.0,
        "stopped_samples": stopped,
        "truncated_samples": truncated,
        "error_samples": errors,
        "total_samples": total_samples,
        "total_output_tokens": total_out_toks,
        "elapsed_s": round(dt, 2),
        "agg_tok_per_s": round(total_out_toks / dt, 1),
        "output_dir": str(out_dir),
        **({"inst_level_strict_acc": round(sum(inst_accs) / len(inst_accs), 4)} if inst_accs else {}),
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Finished API benchmark %s: %s", canon, json.dumps(summary))
    if tracker is not None:
        tracker.log_benchmark_result(canon, summary)
    return summary


def _run_coroutine_sync(coro: tp.Coroutine[tp.Any, tp.Any, tp.Any]) -> tp.Any:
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
    """Run one or more OpenAI-API benchmarks sequentially and write a combined summary."""
    bench_list = [benchmarks] if isinstance(benchmarks, str) else list(benchmarks)
    results_map: dict[str, dict[str, tp.Any]] = {}
    summaries: list[dict[str, tp.Any]] = []
    out_dir = _resolve_out_dir(config.output_dir)

    async def _run_all() -> None:
        for bench in bench_list:
            spec = get_benchmark_spec(bench)
            canonical = spec.id if spec is not None else bench
            provided = (
                (items_by_benchmark.get(bench) or items_by_benchmark.get(canonical)) if items_by_benchmark else None
            )
            summary = await run_api_benchmark(
                canonical,
                config=config,
                items=provided,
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
    "_safe_eval_math_float",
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
