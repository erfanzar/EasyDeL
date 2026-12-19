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
"""Verifiable rule-based reward functions for RLVR training."""

from __future__ import annotations

import json
import math
import re
import typing as tp

_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_HASH_ANSWER_RE = re.compile(r"####[ \t]*([^\r\n#]+)")
_FRAC_RE = re.compile(r"^([+-]?)\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$")
_SQRT_RE = re.compile(r"^([+-]?)\\sqrt\{([^{}]+)\}$")
_SIMPLE_FRAC_RE = re.compile(r"^([+-]?\d[\d,]*(?:\.\d+)?)/([+-]?\d[\d,]*(?:\.\d+)?)$")
_TEXT_WRAPPER_RE = re.compile(r"^\\(?:text|mathrm|mathbf|operatorname)\{([^{}]+)\}$")
_MATH_IDENTIFIERS = frozenset({"pi", "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "sqrt", "inf"})
_INLINE_DOLLAR_RE = re.compile(r"\$([^$\n]+)\$")
_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")
_TRAILING_MATH_SPAN_RE = re.compile(
    r"([+-]?(?:\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\d[\d,]*(?:\.\d+)?/\d[\d,]*(?:\.\d+)?))"
)


def _extract_boxed_contents(text: str) -> list[str]:
    """Extract all balanced-brace ``\\boxed{...}`` payloads in appearance order."""
    results: list[str] = []
    marker, idx = r"\boxed{", 0
    while (start := text.find(marker, idx)) != -1:
        pos = content_start = start + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            depth += (text[pos] == "{") - (text[pos] == "}")
            pos += 1
        if depth == 0:
            results.append(text[content_start : pos - 1])
            idx = pos
        else:
            idx = content_start
    return results


def _normalize_number(text: str) -> str | None:
    """Strip formatting and return a canonical ``str(float(...))``, or ``None`` if non-numeric."""
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == "$" and cleaned[-1] == "$":
        cleaned = cleaned[1:-1].strip()
    while wrapper := _TEXT_WRAPPER_RE.match(cleaned):
        cleaned = wrapper.group(1).strip()

    compact = cleaned.replace(" ", "")
    if m := _SQRT_RE.fullmatch(compact):
        sign, radicand = m.groups()
        norm = _normalize_number(radicand)
        if norm is None or float(norm) < 0:
            return None
        val = math.sqrt(float(norm))
        return str(-val if sign == "-" else val)

    if m := _FRAC_RE.match(compact):
        sign, num_s, den_s = m.groups()
        num_n, den_n = _normalize_number(num_s), _normalize_number(den_s)
        if num_n is None or den_n is None or float(den_n) == 0.0:
            return None
        val = float(num_n) / float(den_n)
        val = -val if sign == "-" else val
        return str(val) if math.isfinite(val) else None

    if m := _SIMPLE_FRAC_RE.match(compact):
        try:
            num_v, den_v = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
        except ValueError:
            return None
        if den_v == 0.0:
            return None
        val = num_v / den_v
        return str(val) if math.isfinite(val) else None

    numeric = compact.replace(",", "")
    if not numeric:
        return None
    try:
        val = float(numeric)
    except ValueError:
        return None
    return str(val) if math.isfinite(val) else None


def _is_standalone_math_expr(text: str) -> bool:
    """Return True when ``text`` looks like a standalone math expression rather than prose."""
    cleaned = text.strip().rstrip(".")
    if not cleaned:
        return False
    if _normalize_number(cleaned) is not None:
        return True
    s = cleaned
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s))]
    return not any(w not in _MATH_IDENTIFIERS for w in words) and bool(re.search(r"[0-9\\]", s))


def _marked_answer(text: str) -> str | None:
    """Extract the last ``\\boxed{...}`` or GSM8K ``#### ...`` answer payload."""
    for raw_box in reversed(_extract_boxed_contents(text)):
        if ans := raw_box.strip():
            return ans
    for m in reversed(list(_HASH_ANSWER_RE.finditer(text))):
        cand = m.group(1).strip()
        if not cand:
            continue
        if text[m.end() :].strip() and not _is_standalone_math_expr(cand):
            continue
        return cand
    return None


def _extract_unmarked_answer(line: str) -> str | None:
    """Extract a standalone math expression, equation RHS, or trailing number from one line."""
    cand = line.strip()
    if not cand:
        return None
    trimmed = cand.rstrip(".")
    for probe in (cand, trimmed):
        if (num := _normalize_number(probe)) is not None:
            return num
    if _is_standalone_math_expr(trimmed):
        return trimmed
    if "=" in cand:
        if (rhs := _extract_unmarked_answer(cand.rsplit("=", 1)[-1].strip())) is not None:
            return rhs
    for pat in (_INLINE_DOLLAR_RE, _INLINE_PAREN_MATH_RE):
        if spans := [m.strip() for m in pat.findall(cand) if m.strip()]:
            span = spans[-1].rstrip(".")
            return _normalize_number(span) or span
    if math_spans := _TRAILING_MATH_SPAN_RE.findall(cand):
        span = math_spans[-1].strip()
        return _normalize_number(span) or span
    for num in reversed(_NUMBER_RE.findall(cand)):
        if (norm := _normalize_number(num)) is not None:
            return norm
    return None


def _extract_answer(text: str) -> str | None:
    """Extract a marked answer expression or fall back to the final line's unmarked answer."""
    if (marked := _marked_answer(text)) is not None:
        tail = text.rsplit(marked, 1)[-1]
        if not marked.isalpha() or not _NUMBER_RE.search(tail):
            return marked
        text = tail
    return _extract_unmarked_answer(text.strip().rsplit("\n", 1)[-1])


def _symbolic_math_equivalent(predicted: str, gold: str, *, tolerance: float = 1e-6) -> bool:
    """Compare two mathematical answer strings numerically and (when installed) symbolically."""
    pred_c, gold_c = predicted.strip(), gold.strip()
    if not pred_c or not gold_c:
        return False
    if pred_c == gold_c:
        return True
    p_num, g_num = _normalize_number(pred_c), _normalize_number(gold_c)
    if p_num is not None and g_num is not None:
        try:
            return abs(float(p_num) - float(g_num)) <= tolerance
        except (ValueError, TypeError):
            return p_num == g_num

    def _strip_d(s: str) -> str:
        s = s.strip()
        return s[1:-1].strip() if (len(s) >= 2 and s[0] == "$" and s[-1] == "$") else s

    p_math, g_math = _strip_d(pred_c), _strip_d(gold_c)
    if p_math == g_math:
        return True
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        cfgs = [LatexExtractionConfig(), ExprExtractionConfig()]
        pg, pp = parse(f"${g_math}$", extraction_config=cfgs), parse(f"${p_math}$", extraction_config=cfgs)
        if pg and pp and bool(verify(pg, pp, float_rounding=6)):
            return True
    except Exception:
        pass
    return p_math.replace(" ", "") == g_math.replace(" ", "")


def _to_text_list(completions: tp.Any) -> list[str]:
    """Coerce a completions payload into a list of plain strings."""
    if completions is None:
        return []

    def _content(v: tp.Any) -> str:
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            if "content" in v:
                return _content(v["content"])
            return _content(v.get("text", "")) if v.get("type") in {"text", "output_text"} else ""
        if isinstance(v, (list, tuple)):
            return "".join(_content(p) for p in v)
        return "" if v is None else str(v)

    items = [completions] if isinstance(completions, (str, dict)) else list(completions)
    return [_content(c) for c in items]


def _get_column(batch: dict[str, tp.Any] | None, key: str, n: int) -> list[tp.Any]:
    """Read a per-example column from ``batch``, broadcast prompt-major to length ``n``."""
    if batch is None or (col := batch.get(key)) is None:
        return [None] * n
    if isinstance(col, str):
        return [col] * n
    try:
        result = list(col)
    except TypeError:
        return [col] * n
    if 0 < len(result) < n and n % len(result) == 0:
        return [v for v in result for _ in range(n // len(result))]
    if 0 < len(result) < n:
        raise ValueError(
            f"Reward metadata column {key!r} has {len(result)} entries, which does not divide the {n} completions; "
            "cannot align it prompt-major with the rollout layout."
        )
    if len(result) < n:
        result.extend([None] * (n - len(result)))
    return result


def _normalize_text(text: str, *, lower: bool = True, strip_punctuation: bool = False) -> str:
    """Canonicalise whitespace (and optionally case/punctuation) for exact-match checks."""
    t = text.strip().lower() if lower else text.strip()
    if strip_punctuation:
        t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


class _BaseVerifier:
    """Shared completion-coercion dispatch for rule-based RLVR verifiers."""

    _empty_on_none: tp.ClassVar[bool] = True

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        raise NotImplementedError

    def __call__(
        self,
        *,
        prompts: tp.Any = None,
        completions: tp.Any = None,
        batch: dict[str, tp.Any] | None = None,
        **kwargs: tp.Any,
    ) -> list[float]:
        if completions is None:
            return [] if self._empty_on_none else [0.0]
        return self._score_texts(_to_text_list(completions), batch)


class MathVerifier(_BaseVerifier):
    """Rule-based math verifier comparing ``\\boxed{}`` / ``####`` / numeric answers against gold."""

    _empty_on_none = False

    def __init__(self, answer_key: str = "answer", tolerance: float = 1e-6):
        self._answer_key = answer_key
        self._tolerance = tolerance

    def _get_gold_answers(self, batch: dict[str, tp.Any] | None, n: int) -> list[str | None]:
        if batch is None:
            return [None] * n
        out: list[str | None] = []
        for ans in _get_column(batch, self._answer_key, n):
            if ans is None:
                out.append(None)
            elif isinstance(ans, str):
                answer = _marked_answer(ans) or ans.strip()
                out.append(_normalize_number(answer) or answer or None)
            else:
                out.append(_normalize_number(str(ans)))
        return out + [None] * max(0, n - len(out))

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        rewards: list[float] = []
        for text, gold in zip(texts, self._get_gold_answers(batch, len(texts)), strict=False):
            if gold is None:
                rewards.append(0.0)
                continue
            cand = _extract_answer(text) if _normalize_number(gold) is not None else (_marked_answer(text) or text)
            rewards.append(
                1.0 if (cand is not None and _symbolic_math_equivalent(cand, gold, tolerance=self._tolerance)) else 0.0
            )
        return rewards


class CodeVerifier(_BaseVerifier):
    """Sandboxed code-execution verifier against per-example test cases."""

    _empty_on_none = False

    def __init__(self, timeout: float = 10.0, test_key: str = "tests", use_jail: str = "auto"):
        from .._shared.sandbox import Sandbox

        self._timeout = timeout
        self._test_key = test_key
        self._use_jail = use_jail
        self._sandbox = Sandbox(timeout=self._timeout, use_jail=self._use_jail)

    @staticmethod
    def _extract_code(text: str) -> str | None:
        for pat in (r"```(?:python)?\s*\n(.*?)```", r"<code>(.*?)</code>"):
            if m := re.search(pat, text, re.DOTALL):
                return m.group(1).strip()
        return None

    def _run_tests(self, code: str, test_code: str) -> bool:
        _, passed = self._sandbox.run_python_with_sentinel(code, test_code)
        return passed

    def _get_tests(self, batch: dict[str, tp.Any] | None, n: int) -> list[str | None]:
        return _get_column(batch, self._test_key, n)

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        return [
            1.0 if (test_code and (code := self._extract_code(text)) and self._run_tests(code, test_code)) else 0.0
            for text, test_code in zip(texts, self._get_tests(batch, len(texts)), strict=False)
        ]


class FormatVerifier(_BaseVerifier):
    """Regex format-compliance verifier."""

    _empty_on_none = False

    def __init__(self, pattern: str, require_full_match: bool = False):
        self._pattern = re.compile(pattern, re.DOTALL)
        self._full = require_full_match

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        match_fn = self._pattern.fullmatch if self._full else self._pattern.search
        return [1.0 if match_fn(text) else 0.0 for text in texts]


class LengthPenaltyVerifier(_BaseVerifier):
    """Linear length-proximity reward around ``target_length``."""

    _empty_on_none = False

    def __init__(self, target_length: int = 500, min_length: int = 10, max_length: int | None = None):
        self._target = int(target_length)
        self._min = int(min_length)
        self._max = None if max_length is None else int(max_length)

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        denom = max(self._target, 1)
        return [
            0.0
            if (len(t) < self._min or (self._max is not None and len(t) > self._max))
            else max(0.0, 1.0 - abs(len(t) - self._target) / denom)
            for t in texts
        ]


class ExactMatchVerifier(_BaseVerifier):
    """Normalised exact-match verifier with optional regex answer extraction."""

    def __init__(
        self,
        answer_key: str = "answer",
        extract_pattern: str | None = None,
        case_sensitive: bool = False,
        strip_punctuation: bool = False,
    ):
        self._answer_key = answer_key
        self._extract = re.compile(extract_pattern, re.DOTALL) if extract_pattern else None
        self._lower = not case_sensitive
        self._strip_punct = strip_punctuation

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        rewards: list[float] = []
        for text, gold in zip(texts, _get_column(batch, self._answer_key, len(texts)), strict=False):
            if gold is None:
                rewards.append(0.0)
                continue
            cand = text
            if self._extract is not None:
                matches = list(self._extract.finditer(text))
                if not matches:
                    cand = ""
                elif self._extract.groups == 0:
                    cand = matches[-1].group(0)
                else:
                    non_empty = [g for g in matches[-1].groups() if g is not None and g != ""]
                    cand = non_empty[-1] if non_empty else ""
            pred = _normalize_text(cand, lower=self._lower, strip_punctuation=self._strip_punct)
            target = _normalize_text(str(gold), lower=self._lower, strip_punctuation=self._strip_punct)
            rewards.append(1.0 if (pred == target and pred != "") else 0.0)
        return rewards


class MultipleChoiceVerifier(_BaseVerifier):
    """Multiple-choice option-letter verifier."""

    def __init__(self, answer_key: str = "answer", choices: str = "ABCDE"):
        self._answer_key = answer_key
        self._choices = choices.upper()
        cls = f"[{re.escape(self._choices)}]"
        self._boxed = re.compile(rf"\\boxed\{{\s*({cls})\s*\}}", re.IGNORECASE)
        self._phrase = re.compile(
            rf"(?i:\banswer\s*(?:is\b\s*:?|:))\s*"
            rf"(?:\(\s*(?i:({cls}))\s*\)|({cls})(?![A-Za-z])|(?i:({cls}))(?=[.,;:!?)\]\n]|$))"
        )
        self._lone_upper = re.compile(rf"(?<![A-Za-z])({cls})(?![A-Za-z])")
        self._lone = re.compile(rf"(?<![A-Za-z])({cls})(?![A-Za-z])", re.IGNORECASE)

    def _extract_choice(self, text: str) -> str | None:
        if m := self._boxed.findall(text):
            return m[-1].upper()
        if pm := list(self._phrase.finditer(text)):
            for grp in pm[-1].groups():
                if grp is not None:
                    return grp.upper()
        if lu := self._lone_upper.findall(text):
            return lu[-1].upper()
        lone = self._lone.findall(text)
        return lone[-1].upper() if lone else None

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        return [
            1.0
            if (
                gold is not None
                and (pred := self._extract_choice(text)) is not None
                and pred == str(gold).strip().upper()[:1]
            )
            else 0.0
            for text, gold in zip(texts, _get_column(batch, self._answer_key, len(texts)), strict=False)
        ]


class ContainsVerifier(_BaseVerifier):
    """Required/forbidden keyword verifier supporting binary and graded scoring."""

    def __init__(
        self,
        required: tp.Sequence[str] | None = None,
        forbidden: tp.Sequence[str] | None = None,
        mode: str = "all",
        case_insensitive: bool = True,
        graded: bool = False,
    ):
        if mode not in ("all", "any"):
            raise ValueError(f"mode must be 'all' or 'any'; got {mode!r}.")
        self._required = list(required or ())
        self._forbidden = list(forbidden or ())
        self._mode = mode
        self._ci = case_insensitive
        self._graded = graded

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        req = [k.lower() if self._ci else k for k in self._required]
        forb = [k.lower() if self._ci else k for k in self._forbidden]
        rewards: list[float] = []
        for text in texts:
            hay = text.lower() if self._ci else text
            if any(k in hay for k in forb):
                rewards.append(0.0)
            elif not req:
                rewards.append(1.0)
            else:
                present = [k in hay for k in req]
                if self._graded:
                    rewards.append(sum(present) / len(present))
                else:
                    rewards.append(1.0 if (all(present) if self._mode == "all" else any(present)) else 0.0)
        return rewards


class JSONVerifier(_BaseVerifier):
    """Valid-JSON and optional required-key coverage verifier."""

    _JSON_FENCE = re.compile(r"```json\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
    _FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)
    _PARSE_FAILURE = object()

    def __init__(self, required_keys: tp.Sequence[str] | None = None, graded: bool = False):
        self._required = list(required_keys or ())
        self._graded = graded

    def _parse(self, text: str) -> tp.Any:
        candidates = [b.strip() for b in reversed(self._JSON_FENCE.findall(text))]
        for b in reversed(self._FENCE.findall(text)):
            if (sb := b.strip()) not in candidates:
                candidates.append(sb)
        stripped = text.strip()
        candidates.append(stripped)
        for lo, hi in (("{", "}"), ("[", "]")):
            s, e = stripped.find(lo), stripped.rfind(hi)
            if s != -1 and e > s:
                candidates.append(stripped[s : e + 1])
        for cand in candidates:
            try:
                return json.loads(cand)
            except (ValueError, TypeError):
                continue
        return self._PARSE_FAILURE

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        rewards: list[float] = []
        for text in texts:
            obj = self._parse(text)
            if obj is self._PARSE_FAILURE:
                rewards.append(0.0)
            elif not self._required:
                rewards.append(1.0)
            else:
                keys = obj.keys() if isinstance(obj, dict) else ()
                present = [k in keys for k in self._required]
                rewards.append((sum(present) / len(present)) if self._graded else (1.0 if all(present) else 0.0))
        return rewards


class ReasoningFormatVerifier(_BaseVerifier):
    """R1-style ``<think>...</think>`` + final answer-marker format verifier."""

    _ANSWER_MARKERS = (
        re.compile(r"\\boxed\{.+?\}", re.DOTALL),
        re.compile(r"<answer>.+?</answer>", re.DOTALL),
        re.compile(r"####\s*\S+"),
    )

    def __init__(self, think_open: str = "<think>", think_close: str = "</think>"):
        self._think_open = think_open
        self._think_close = think_close

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        rewards: list[float] = []
        for text in texts:
            o_idx, c_idx = text.find(self._think_open), text.find(self._think_close)
            think_ok = (
                text.count(self._think_open) == 1
                and text.count(self._think_close) == 1
                and o_idx != -1
                and c_idx > o_idx
                and text[o_idx + len(self._think_open) : c_idx].strip() != ""
            )
            tail = text[c_idx + len(self._think_close) :] if think_ok else text
            rewards.append(
                (0.5 if think_ok else 0.0) + (0.5 if any(m.search(tail) for m in self._ANSWER_MARKERS) else 0.0)
            )
        return rewards


class RepetitionPenaltyVerifier(_BaseVerifier):
    """Distinct word n-gram diversity verifier."""

    def __init__(self, ngram: int = 3):
        self._n = max(1, int(ngram))

    def _score_texts(self, texts: list[str], batch: dict[str, tp.Any] | None) -> list[float]:
        rewards: list[float] = []
        for text in texts:
            toks = text.split()
            if len(toks) < self._n:
                rewards.append(1.0)
            else:
                ngrams = [tuple(toks[i : i + self._n]) for i in range(len(toks) - self._n + 1)]
                rewards.append(len(set(ngrams)) / len(ngrams))
        return rewards


class CompositeVerifier:
    """Weighted combination of multiple verifiers."""

    def __init__(
        self,
        verifiers: tp.Sequence[tp.Callable[..., list[float]]],
        weights: tp.Sequence[float] | None = None,
    ):
        self._verifiers = list(verifiers)
        w = [1.0] * len(self._verifiers) if weights is None else list(weights)
        if len(w) != len(self._verifiers):
            raise ValueError(f"weights length {len(w)} != verifiers length {len(self._verifiers)}.")
        self._weights = [float(x) for x in w]

    def __call__(
        self,
        *,
        prompts: tp.Any = None,
        completions: tp.Any = None,
        batch: dict[str, tp.Any] | None = None,
        **kwargs: tp.Any,
    ) -> list[float]:
        n = len(_to_text_list(completions))
        per_v = [
            [0.0] * n
            if (scores := v(prompts=prompts, completions=completions, batch=batch, **kwargs)) is None
            else [0.0 if s is None else float(s) for s in scores]
            for v in self._verifiers
        ]
        if not per_v:
            return [0.0] * n
        length = min(len(s) for s in per_v)
        return [sum(w * s[i] for w, s in zip(self._weights, per_v, strict=True)) for i in range(length)]
