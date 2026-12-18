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

"""eSurge adapter implementing the ``lm-evaluation-harness`` LM interface."""

from __future__ import annotations

import collections.abc
import inspect
import re
import uuid
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from jax.scipy.special import logsumexp

from easydel.infra.utils import ProcessingClassType

from ..esurge import eSurge
from ..esurge.utils import truncate_tokens
from ._math_utils import (
    extract_numeric_math_answer,
    normalize_math_generation,
    normalize_number_candidate,
)

_extract_math_answer = extract_numeric_math_answer
_normalize_math_generation = normalize_math_generation
_normalize_number_candidate = normalize_number_candidate

if TYPE_CHECKING:
    from easydel.inference.sampling_params import SamplingParams

logger = get_logger("eSurgeLMEvalAdapter")

try:
    from lm_eval.api.model import LM  # type:ignore
except Exception:
    LM = object  # type: ignore[misc]
    logger.warning("consider installing easydel[torch, lm_eval] if you want to use `eSurgeLMEvalAdapter`.", stacklevel=1)

_DEFAULT_REQUEST_ID_PREFIX = "lm_eval"
_DEFAULT_MATH_ANSWER_TASK_HINTS = ("gsm8k", "mgsm", "afrimgsm", "tinygsm8k", "gsm_plus")
_PAGED_ATTN_MECHANISMS = frozenset(
    {
        "ragged_page_attention_v2",
        "ragged_page_attention_v3",
        "multi_latent_ragged_page_attention_v1",
        "multi_latent_ragged_page_attention_v2",
        "paged_flash_attention",
        "unified_attention",
    }
)


def _chunked(seq: list[Any], size: int) -> Iterable[list[Any]]:
    if size <= 0:
        raise ValueError("chunk size must be > 0")
    for start in range(0, len(seq), size):
        yield seq[start : start + size]


def _first_token_id(value: Any) -> int | None:
    if isinstance(value, list | tuple):
        value = value[0] if value else None
    return int(value) if value is not None else None


def _extract_instance_args(instance: Any) -> Any:
    if hasattr(instance, "args"):
        return instance.args
    if hasattr(instance, "arguments"):
        return instance.arguments
    return instance


def _trim_stop_sequences(text: str, stop: list[str]) -> str:
    if not stop:
        return text
    earliest = None
    for s in stop:
        if s and (idx := text.find(s)) != -1 and (earliest is None or idx < earliest):
            earliest = idx
    return text if earliest is None else text[:earliest]


def _fallback_maybe_truncate(
    prompt_token_ids: list[int],
    *,
    max_gen_toks: int,
    max_model_len: int | None,
    side: str = "left",
    verbose: bool = False,
) -> tuple[list[int], int]:
    del verbose
    request_max_tokens = max(1, int(max_gen_toks))
    if max_model_len is None:
        return list(prompt_token_ids), request_max_tokens
    model_limit = max(1, int(max_model_len))
    request_max_tokens = min(request_max_tokens, model_limit)
    truncated_prompt, _ = truncate_tokens(list(prompt_token_ids), max(model_limit - request_max_tokens, 0), side)
    return list(truncated_prompt), request_max_tokens


def _postprocess_generation_text(generation: str, stop: list[str] | str | None, think_end_token: str | None) -> str:
    if think_end_token:
        _, sep, visible = generation.partition(think_end_token)
        if sep:
            generation = visible
    return _trim_stop_sequences(generation, _normalize_stop_list(stop))


def _strip_empty_reasoning_scaffold(
    rendered_prompt: str,
    think_start_token: str | None,
    think_end_token: str | None,
) -> str:
    """Remove trailing tokenizer-injected empty ``<think></think>`` scaffold from rendered prompts."""
    if not rendered_prompt:
        return rendered_prompt
    pattern = (
        rf"{re.escape(think_start_token)}\s*{re.escape(think_end_token)}(?:\s*\n)?"
        if think_start_token and think_end_token
        else r"<think>\s*</think>(?:\s*\n)?"
    )
    matches = list(re.finditer(pattern, rendered_prompt))
    if not matches:
        return rendered_prompt
    last = matches[-1]
    return rendered_prompt[: last.start()] + rendered_prompt[last.end() :]


def _freeze_generation_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_generation_value(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze_generation_value(v) for v in value)
    if isinstance(value, set | frozenset):
        return tuple(sorted(_freeze_generation_value(v) for v in value))
    if hasattr(value, "tolist") and callable(value.tolist):
        return _freeze_generation_value(value.tolist())
    return value


def _coerce_optional_bool(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def _normalize_stop_list(stop_value: Any) -> list[str]:
    if stop_value is None:
        return []
    if isinstance(stop_value, str):
        return [stop_value]
    if isinstance(stop_value, Iterable):
        return [str(s) for s in stop_value if s is not None]
    return [str(stop_value)]


def _merge_stop_lists(existing_stops: Any, requested_stops: Any) -> list[str]:
    merged = _normalize_stop_list(existing_stops)
    for stop in _normalize_stop_list(requested_stops):
        if stop not in merged:
            merged.append(stop)
    return merged


def _coerce_sampling_params_template(
    sampling_params: SamplingParams | collections.abc.Mapping[str, Any] | None,
) -> tuple[SamplingParams | None, frozenset[str]]:
    if sampling_params is None:
        return None, frozenset()
    from easydel.inference.sampling_params import SamplingParams

    if isinstance(sampling_params, SamplingParams):
        default_max_tokens = SamplingParams().max_tokens
        explicit = frozenset(
            f.name
            for f in dataclass_fields(SamplingParams)
            if f.init and not (f.name == "max_tokens" and sampling_params.max_tokens == default_max_tokens)
        )
        return sampling_params.clone(), explicit
    if isinstance(sampling_params, collections.abc.Mapping):
        valid = {f.name for f in dataclass_fields(SamplingParams) if f.init}
        return SamplingParams(**dict(sampling_params)), frozenset(str(k) for k in sampling_params if str(k) in valid)
    raise TypeError("`sampling_params` must be a SamplingParams instance or a mapping of SamplingParams kwargs.")


def _is_math_answer_task(task_name: str | None, task_hints: tuple[str, ...]) -> bool:
    return bool(task_name) and any(hint in task_name.lower() for hint in task_hints)


def _get_rolling_token_windows(
    token_list: list[int],
    *,
    prefix_token: int,
    max_seq_len: int,
    context_len: int,
) -> Iterable[tuple[list[int], list[int]]]:
    """Port of ``lm_eval.utils.get_rolling_token_windows``."""
    if not token_list:
        return
    if not (1 <= context_len <= max_seq_len):
        raise ValueError(f"context_len must be in [1, {max_seq_len}], got {context_len}")
    pred_len = max_seq_len - context_len + 1
    first_seq_len = min(max_seq_len, len(token_list))
    yield [prefix_token, *token_list[: first_seq_len - 1]], token_list[:first_seq_len]
    predicted = first_seq_len
    while predicted < len(token_list):
        window_pred_len = min(len(token_list) - predicted, pred_len)
        window_end = predicted + window_pred_len
        yield (
            token_list[window_end - max_seq_len - 1 : window_end - 1],
            token_list[window_end - window_pred_len : window_end],
        )
        predicted += window_pred_len


def _make_disjoint_window(context: list[int], continuation: list[int]) -> tuple[list[int], list[int]]:
    """Port of ``lm_eval.utils.make_disjoint_window``."""
    if not continuation:
        return context, continuation
    return context[: len(context) - (len(continuation) - 1)], continuation


def _mech_name(cfg: Any, attr: str) -> str:
    val = getattr(cfg, attr, None)
    if hasattr(val, "value"):
        val = val.value
    return str(val).lower() if val is not None else ""


class eSurgeLMEvalAdapter(LM):  # pyright: ignore[reportUntypedBaseClass]
    """Adapter exposing an :class:`eSurge` engine to ``lm-evaluation-harness``."""

    def __init__(
        self,
        surge: eSurge,
        processor: ProcessingClassType,
        max_length: int = 8192,
        max_new_tokens: int = 2048,
        hard_max_new_tokens: bool = False,
        enable_thinking: bool = False,
        chat_template_args: dict[str, Any] | None = None,
        think_start_token: str | None = None,
        think_end_token: str | None = None,
        ignore_benchmark_eos_flags: bool = False,
        top_p: float = 0.95,
        temperature: float = 0.0,
        batch_size: int | None = None,
        sampling_params: SamplingParams | collections.abc.Mapping[str, Any] | None = None,
        normalize_math_answers: bool = True,
        math_answer_task_hints: tuple[str, ...] | list[str] | None = None,
        add_bos_token: bool = False,
    ):
        super().__init__()
        self.max_length, self.tokenizer = max_length, processor
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = _first_token_id(getattr(self.tokenizer, "eos_token_id", None))

        self.add_bos_token, self.temperature, self.max_new_tokens, self.top_p = (
            bool(add_bos_token),
            temperature,
            max_new_tokens,
            top_p,
        )
        self.hard_max_new_tokens = bool(hard_max_new_tokens)
        self.chat_template_args = dict(chat_template_args or {})
        self.enable_thinking = bool(self.chat_template_args.pop("enable_thinking", enable_thinking))
        self.think_start_token = (
            think_start_token if think_start_token is not None else getattr(surge, "think_start_token", None)
        )
        self.think_end_token = (
            think_end_token if think_end_token is not None else getattr(surge, "think_end_token", None)
        )
        self.ignore_benchmark_eos_flags = bool(ignore_benchmark_eos_flags)
        self.sampling_params, self._sampling_params_template_fields = _coerce_sampling_params_template(sampling_params)
        self.truncation_side = str(getattr(surge, "truncate_mode", "left") or "left")
        self.normalize_math_answers = normalize_math_answers

        if math_answer_task_hints is None:
            raw_hints: Iterable[str] = _DEFAULT_MATH_ANSWER_TASK_HINTS
        elif isinstance(math_answer_task_hints, str):
            raw_hints = (math_answer_task_hints,)
        elif isinstance(math_answer_task_hints, Iterable):
            raw_hints = math_answer_task_hints
        else:
            raise TypeError("math_answer_task_hints must be None, a string, or an iterable of strings")
        self.math_answer_task_hints = tuple(h for hint in raw_hints if (h := str(hint).strip().lower()))

        self.surge, self._batch_size = surge, batch_size or surge.max_num_seqs
        self.model = getattr(getattr(surge, "runner", None), "model", None)
        self._scoring_model = self._scoring_logits_fn = self._decode_supports_skip_special = (
            self._decode_supports_spaces_between
        ) = self._chat_template_signature = None
        self._chat_template_sig_resolved = self.setup_complete = False
        self._setup()

    def _setup(self):
        if self.setup_complete:
            return
        if not self.surge._scheduler_running:
            self.surge.initiate()
        self.setup_complete = True

    def stop(self):
        """Terminate the underlying ``eSurge`` scheduler thread."""
        if self.surge:
            self.surge.terminate()

    def _build_scoring_model(self):
        if self.model is None:
            raise RuntimeError("Scoring model is not available on the eSurge engine (missing `surge.runner.model`).")
        getter = getattr(getattr(self.model, "config", None), "get_text_config", None)
        text_cfg = getter() if callable(getter) else getattr(self.model, "config", None)
        if _mech_name(text_cfg, "attn_mechanism") in _PAGED_ATTN_MECHANISMS or (
            _mech_name(text_cfg, "decode_attn_mechanism") in _PAGED_ATTN_MECHANISMS
        ):
            try:
                compat = self.model.new_graphdef(
                    recursive_update=True, attn_mechanism="vanilla", decode_attn_mechanism="vanilla"
                )
                return self.model.merge_module(compat, self.model.graphstate, self.model.graphother)
            except Exception:
                logger.warning(
                    "Failed to build non-paged scoring model; falling back to eSurge runner model.", exc_info=True
                )
        return self.model

    def _get_scoring_model(self):
        if self._scoring_model is None:
            self._scoring_model = self._build_scoring_model()
        return self._scoring_model

    def _get_scoring_logits_fn(self):
        if self._scoring_logits_fn is None:
            scoring_model = self._get_scoring_model()

            @spx.jit
            def _forward(model, input_ids, attention_mask):
                return model(input_ids=input_ids, attention_mask=attention_mask).logits

            self._scoring_logits_fn = lambda input_ids, attention_mask: _forward(
                scoring_model, input_ids, attention_mask
            )
        return self._scoring_logits_fn

    def _generate(
        self,
        prompts: list[str],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop_sequences: list[list[str]] | None = None,
        generation_kwargs: list[dict[str, Any]] | None = None,
        allow_per_request_sampling_overrides: bool = True,
    ) -> list[str]:
        if not self.setup_complete:
            self._setup()
        if not prompts:
            return []

        from easydel.inference.sampling_params import SamplingParams

        default_max, default_top_p, default_temp = (
            self.max_gen_toks if max_tokens is None else max_tokens,
            self.top_p if top_p is None else top_p,
            self.temperature if temperature is None else temperature,
        )
        try:
            from lm_eval.models.utils import handle_stop_sequences, maybe_truncate, normalize_gen_kwargs  # type: ignore
        except Exception:
            handle_stop_sequences, maybe_truncate, normalize_gen_kwargs = None, _fallback_maybe_truncate, None

        eos_text: str | None = None
        if (eot := self.eot_token_id) is not None:
            try:
                eos_text = self.tok_decode([int(eot)], skip_special_tokens=False)
            except Exception:
                pass

        sp_fields = tuple(f.name for f in dataclass_fields(SamplingParams) if f.init)
        norm_reqs, prep_prompts = [], list(prompts)
        for i, ptext in enumerate(prompts):
            kw = dict(generation_kwargs[i]) if generation_kwargs is not None and i < len(generation_kwargs) else {}
            if stop_sequences is not None and not self.ignore_benchmark_eos_flags:
                kw.setdefault("until", stop_sequences[i] if i < len(stop_sequences) else [])
            if normalize_gen_kwargs is not None:
                kw = normalize_gen_kwargs(kw, self.max_gen_toks)

            forced = self.sampling_params.clone() if self.sampling_params is not None else None
            tpl = forced is not None
            raw_max = kw.pop("max_gen_toks", kw.pop("max_tokens", None))
            if tpl and "max_tokens" in self._sampling_params_template_fields and forced.max_tokens is not None:
                req_max = forced.max_tokens
            elif self.hard_max_new_tokens or raw_max is None:
                req_max = default_max
            else:
                req_max = raw_max
            if forced is not None:
                forced.max_tokens = int(req_max)

            raw_t, raw_p = kw.pop("temperature", None), kw.pop("top_p", None)
            allow_ov = not tpl and allow_per_request_sampling_overrides
            req_t = raw_t if (allow_ov and raw_t is not None) else default_temp
            req_p = raw_p if (allow_ov and raw_p is not None) else default_top_p
            if _coerce_optional_bool(kw.pop("do_sample", None)) is False and not tpl:
                req_t, req_p = 0.0, 1.0
                kw.pop("top_k", None)
                kw.pop("min_p", None)

            raw_stops = kw.pop("until", kw.pop("stop", []))
            stops = (
                []
                if self.ignore_benchmark_eos_flags
                else (handle_stop_sequences(raw_stops, eos=eos_text) if handle_stop_sequences else raw_stops)
            )

            try:
                pids = [int(tok) for tok in self.tok_encode(ptext)]
                tids, req_max = maybe_truncate(
                    pids,
                    max_gen_toks=int(req_max),
                    max_model_len=self.max_length,
                    side=self.truncation_side,
                    verbose=False,
                )
                if tids != pids:
                    ptext = self.tok_decode(tids, skip_special_tokens=False, spaces_between_special_tokens=False)
            except Exception as exc:
                logger.debug("Prompt truncation failed, using original: %s", exc)
                ptext = prompts[i]
            prep_prompts[i] = ptext

            eff_t, eff_p = float(req_t), float(req_p)
            sp_kw: dict[str, Any] = {
                "max_tokens": int(req_max),
                "temperature": eff_t,
                "top_p": eff_p,
                "stop": _normalize_stop_list(stops),
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                "n": 1,
            }
            if tpl:
                sp_kw.update(
                    {fn: getattr(forced, fn) for fn in sp_fields if fn in self._sampling_params_template_fields}
                )
                sp_kw.update(max_tokens=int(req_max), n=1, stop=_merge_stop_lists(sp_kw.get("stop"), stops))
                if not allow_per_request_sampling_overrides:
                    sp_kw.update(temperature=eff_t, top_p=eff_p, **({"top_k": 0, "min_p": 0.0} if eff_t <= 0.0 else {}))

            extra_args = kw.pop("extra_args", None)
            passthrough = dict(extra_args) if isinstance(extra_args, dict) else {}
            for k, v in kw.items():
                if not (tpl and k in sp_fields):
                    (sp_kw if (k in sp_fields and k not in {"n", "best_of"}) else passthrough)[k] = v
            if passthrough:
                sp_kw["extra_args"] = passthrough
            norm_reqs.append(SamplingParams(**sp_kw))

        groups: dict[tuple[Any, ...], dict[str, Any]] = {}
        for i, sp in enumerate(norm_reqs):
            key = tuple((fn, _freeze_generation_value(getattr(sp, fn))) for fn in sp_fields)
            groups.setdefault(key, {"sp": sp, "idx": []})["idx"].append(i)

        outputs = [""] * len(prompts)
        for g in groups.values():
            sp, idxs = g["sp"], g["idx"]
            gprompts = [prep_prompts[i] for i in idxs]
            rids = [f"{_DEFAULT_REQUEST_ID_PREFIX}-{uuid.uuid4().hex}" for _ in gprompts]
            results = self.surge.generate(prompts=gprompts, sampling_params=sp, request_id=rids, use_tqdm=False)
            by_id = {r.request_id: r for r in results}
            eff_stops = [] if sp.include_stop_str_in_output else list(sp.stop)
            for idx, rid in zip(idxs, rids, strict=False):
                if rid not in by_id:
                    raise RuntimeError(f"eSurge.generate returned {len(results)}/{len(rids)} outputs; missing {rid!r}.")
                out = by_id[rid]
                outputs[idx] = _postprocess_generation_text(
                    getattr(out, "accumulated_text", "") or out.get_text(), eff_stops, self.think_end_token
                )
        return outputs

    @staticmethod
    def _parse_instances(instances) -> tuple[list[str], list[dict[str, Any]]]:
        prompts, gen_kwargs_list = [], []
        for instance in instances:
            args = _extract_instance_args(instance)
            prompts.append(str(args[0]) if args else "")
            cfg = args[1] if len(args) > 1 else None
            gen_kwargs_list.append(
                dict(cfg) if isinstance(cfg, dict) else ({"until": list(cfg)} if isinstance(cfg, list | tuple) else {})
            )
        return prompts, gen_kwargs_list

    def _maybe_normalize_math(self, generations: list[str], instances) -> list[str]:
        if not self.normalize_math_answers:
            return generations
        return [
            _normalize_math_generation(gen)
            if _is_math_answer_task(getattr(inst, "task_name", None), self.math_answer_task_hints)
            else gen
            for gen, inst in zip(generations, instances, strict=False)
        ]

    def generate_until(self, instances, disable_tqdm: bool = False):
        """Generate text until stop sequences are reached."""
        del disable_tqdm
        prompts, generation_kwargs = self._parse_instances(instances)
        return self._maybe_normalize_math(self._generate(prompts, generation_kwargs=generation_kwargs), instances)

    @property
    def eot_token_id(self):
        return _first_token_id(getattr(self.tokenizer, "eos_token_id", None))

    @property
    def max_length(self):
        return self._max_length

    @max_length.setter
    def max_length(self, value):
        self._max_length = value

    @property
    def max_gen_toks(self):
        return self.max_new_tokens

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return "cpu"

    @property
    def tokenizer_name(self):
        for attr in ("name_or_path", "tokenizer_name"):
            if val := getattr(self.tokenizer, attr, None):
                return val
        return self.tokenizer.__class__.__name__

    def apply_chat_template(self, messages, add_generation_prompt: bool):
        """Apply tokenizer chat template (or plain role/content fallback)."""
        if hasattr(self.tokenizer, "apply_chat_template"):
            template_fn = self.tokenizer.apply_chat_template
            template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
            if not self._chat_template_sig_resolved:
                try:
                    self._chat_template_signature = inspect.signature(template_fn)
                except (TypeError, ValueError):
                    self._chat_template_signature = None
                self._chat_template_sig_resolved = True

            sig = self._chat_template_signature
            added_via_varkw = False
            if sig is not None:
                has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if "continue_final_message" in sig.parameters:
                    template_kwargs["continue_final_message"] = not add_generation_prompt
                if "enable_thinking" in sig.parameters:
                    template_kwargs["enable_thinking"] = self.enable_thinking
                elif has_varkw:
                    template_kwargs["enable_thinking"] = self.enable_thinking
                    added_via_varkw = True
            template_kwargs.update(self.chat_template_args)
            try:
                rendered = template_fn(messages, **template_kwargs)
            except TypeError as exc:
                if (
                    added_via_varkw
                    and "enable_thinking" not in self.chat_template_args
                    and "enable_thinking" in str(exc)
                ):
                    template_kwargs.pop("enable_thinking", None)
                    rendered = template_fn(messages, **template_kwargs)
                else:
                    raise
            except Exception as exc:
                if any(m.get("role") == "system" for m in (messages or [])):
                    logger.debug("Chat template failed with system message, retrying without: %s", exc)
                    rendered = template_fn([m for m in (messages or []) if m.get("role") != "system"], **template_kwargs)
                else:
                    raise
            if not self.enable_thinking:
                rendered = _strip_empty_reasoning_scaffold(rendered, self.think_start_token, self.think_end_token)
            return rendered

        lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in (messages or [])]
        if add_generation_prompt:
            lines.append("assistant:")
        return "\n".join(lines)

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs):
        add_special = False if add_special_tokens is None else add_special_tokens
        try:
            return self.tokenizer.encode(string, add_special_tokens=add_special, **kwargs)
        except TypeError:
            return self.tokenizer.encode(string)

    def tok_decode(
        self,
        tokens,
        *,
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool | None = None,
    ):
        if self._decode_supports_skip_special is None:
            try:
                sig = inspect.signature(self.tokenizer.decode)
            except (TypeError, ValueError):
                sig = None
            self._decode_supports_skip_special = sig is not None and "skip_special_tokens" in sig.parameters
            self._decode_supports_spaces_between = sig is not None and "spaces_between_special_tokens" in sig.parameters

        decode_kwargs: dict[str, Any] = {}
        if self._decode_supports_skip_special:
            decode_kwargs["skip_special_tokens"] = skip_special_tokens
        if spaces_between_special_tokens is not None and self._decode_supports_spaces_between:
            decode_kwargs["spaces_between_special_tokens"] = spaces_between_special_tokens
        try:
            return self.tokenizer.decode(tokens, **decode_kwargs)
        except TypeError:
            return self.tokenizer.decode(tokens)

    @property
    def prefix_token_id(self) -> int:
        bos = _first_token_id(getattr(self.tokenizer, "bos_token_id", None))
        if bos is not None:
            return bos
        eos = self.eot_token_id
        return eos if eos is not None else 0

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        if not context:
            raise ValueError("Context cannot be empty for _encode_pair; use prefix_token_id path instead.")
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = [int(t) for t in self.tok_encode(context + continuation)]
        context_enc = [int(t) for t in self.tok_encode(context)]
        continuation_enc = whole_enc[len(context_enc) :]
        if self.add_bos_token:
            bos_id = _first_token_id(getattr(self.tokenizer, "bos_token_id", None))
            if bos_id is not None and (not context_enc or context_enc[0] != bos_id):
                context_enc = [bos_id, *context_enc]
        return context_enc, continuation_enc

    def _loglikelihood_token_ids(
        self,
        context_token_ids: list[list[int]],
        continuation_token_ids: list[list[int]],
    ) -> list[tuple[float, bool]]:
        if self.model is None:
            raise RuntimeError("Scoring model is not available on the eSurge engine (missing `surge.runner.model`).")
        if len(context_token_ids) != len(continuation_token_ids):
            raise ValueError("context_token_ids and continuation_token_ids must have the same length")

        pad_id = _first_token_id(getattr(self.tokenizer, "pad_token_id", None))
        eos_id = _first_token_id(getattr(self.tokenizer, "eos_token_id", None))
        bos_id = _first_token_id(getattr(self.tokenizer, "bos_token_id", None))
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0
        fallback_prefix = bos_id if bos_id is not None else (eos_id if eos_id is not None else pad_id)

        inputs: list[list[int]] = []
        targets: list[list[int]] = []
        context_lens: list[int] = []
        cont_lens: list[int] = []
        for ctx, cont in zip(context_token_ids, continuation_token_ids, strict=False):
            ctx_ids = [int(t) for t in (ctx or [])] or [fallback_prefix]
            cont_ids = [int(t) for t in (cont or [])]
            if len(cont_ids) > self.max_length:
                raise ValueError(
                    f"Continuation is too long for scoring (len={len(cont_ids)}) with max_length={self.max_length}."
                )
            total_len = len(ctx_ids) + len(cont_ids)
            if total_len > self.max_length + 1:
                drop = total_len - (self.max_length + 1)
                if drop >= len(ctx_ids):
                    raise ValueError(
                        "Context truncation would drop the entire context; "
                        f"got ctx={len(ctx_ids)}, cont={len(cont_ids)}, max_length={self.max_length}."
                    )
                ctx_ids = ctx_ids[drop:]
            full = ctx_ids + cont_ids
            context_lens.append(len(ctx_ids))
            cont_lens.append(len(cont_ids))
            inputs.append(full[:-1] if len(full) >= 2 else [])
            targets.append(full[1:] if len(full) >= 2 else [])

        results: list[tuple[float, bool]] = [(0.0, True) for _ in inputs]
        scored = [
            (i, inputs[i], targets[i], context_lens[i], cont_lens[i]) for i in range(len(inputs)) if cont_lens[i] > 0
        ]
        max_len = max((len(x[1]) for x in scored), default=0)
        if not scored or max_len < 1:
            return results

        padded_len = max(max_len, min(int(self.max_length), max(16, 1 << (max_len - 1).bit_length())))

        def _pad_rows(rows: list[Any], dtype: Any, fill: Any) -> Any:
            return jnp.stack(
                [jnp.pad(jnp.asarray(r, dtype=dtype), (0, padded_len - len(r)), constant_values=fill) for r in rows]
            )

        input_ids_jax = _pad_rows([x[1] for x in scored], jnp.int32, pad_id)
        target_ids_jax = _pad_rows([x[2] for x in scored], jnp.int32, pad_id)
        attention_mask_jax = _pad_rows([jnp.ones((len(x[1]),), dtype=jnp.bool_) for x in scored], jnp.bool_, False)

        scoring_model = self._get_scoring_model()
        mesh = getattr(getattr(self.surge, "runner", None), "mesh", None) or getattr(scoring_model, "mesh", None)
        mesh_ctx = (
            mesh if (mesh is not None and hasattr(mesh, "__enter__") and hasattr(mesh, "__exit__")) else nullcontext()
        )
        with mesh_ctx:
            logits = self._get_scoring_logits_fn()(input_ids_jax, attention_mask_jax)
        if logits is None:
            raise RuntimeError("Model forward did not return logits; cannot compute loglikelihood.")

        # Normalize and accumulate in fp32 even when the LM head emits bf16/fp16.
        logits = logits.astype(jnp.float32)
        token_logprobs = jnp.take_along_axis(logits, target_ids_jax[..., None], axis=-1).squeeze(-1) - logsumexp(
            logits, axis=-1
        )
        start = (jnp.asarray([x[3] for x in scored]) - 1)[:, None]
        score_mask = (
            (jnp.arange(padded_len)[None, :] >= start)
            & (jnp.arange(padded_len)[None, :] < start + jnp.asarray([x[4] for x in scored])[:, None])
            & attention_mask_jax
        )

        seq_ll = jnp.sum(jnp.where(score_mask, token_logprobs, 0.0), axis=-1)
        seq_greedy = jnp.all(jnp.where(score_mask, jnp.argmax(logits, axis=-1) == target_ids_jax, True), axis=-1)
        for (orig_i, *_), ll, is_g in zip(scored, seq_ll, seq_greedy, strict=False):
            results[orig_i] = (float(ll), bool(is_g))
        return results

    def _model_call(self, inps):
        raise NotImplementedError("eSurgeLMEvalAdapter doesn't use _model_call directly")

    def _model_generate(self, context, max_length, eos_token_id):
        raise NotImplementedError("eSurgeLMEvalAdapter doesn't use _model_generate directly")

    def loglikelihood(self, instances, disable_tqdm: bool = False):
        """Compute teacher-forced log-likelihoods for ``(context, continuation)`` instances."""
        del disable_tqdm
        encoded: list[tuple[list[int], list[int]]] = []
        for instance in instances:
            args = _extract_instance_args(instance)
            if len(args) < 2:
                logger.warning("Invalid loglikelihood instance format: %s", instance)
                encoded.append(([self.prefix_token_id], []))
                continue
            context, continuation = str(args[0]), str(args[1])
            if context == "":
                cont_enc = [int(t) for t in self.tok_encode(continuation, add_special_tokens=False)]
                if cont_enc and self.prefix_token_id == cont_enc[0]:
                    encoded.append((cont_enc[:1], cont_enc[1:]))
                else:
                    encoded.append(([self.prefix_token_id], cont_enc))
            else:
                encoded.append(self._encode_pair(context, continuation))

        results: list[tuple[float, bool]] = []
        for chunk in _chunked(encoded, self._batch_size):
            results.extend(self._loglikelihood_token_ids([c for c, _ in chunk], [k for _, k in chunk]))
        return results

    def loglikelihood_rolling(self, instances, disable_tqdm: bool = False):
        """Compute rolling log-likelihoods for perplexity over long sequences."""
        del disable_tqdm
        if not instances:
            return []
        prefix, max_seq_len = int(self.prefix_token_id), int(self.max_length)
        windows: list[tuple[int, list[int], list[int]]] = []
        for req_idx, instance in enumerate(instances):
            args = _extract_instance_args(instance)
            if not args:
                continue
            seq = args[0]
            token_ids = [int(t) for t in seq] if isinstance(seq, list) else self.tok_encode(str(seq))
            for ctx, cont in _get_rolling_token_windows(
                token_ids, prefix_token=prefix, max_seq_len=max_seq_len, context_len=1
            ):
                ctx_d, cont_d = _make_disjoint_window(ctx, cont)
                windows.append((req_idx, ctx_d, cont_d))

        totals = [0.0 for _ in range(len(instances))]
        for chunk in _chunked(windows, self._batch_size):
            scores = self._loglikelihood_token_ids([w[1] for w in chunk], [w[2] for w in chunk])
            for (req_idx, _, _), (ll, _) in zip(chunk, scores, strict=False):
                totals[req_idx] += float(ll)
        return totals

    def greedy_until(self, requests, disable_tqdm: bool = False):
        """Generate completions using deterministic greedy decoding."""
        del disable_tqdm
        prompts, generation_kwargs = self._parse_instances(requests)
        generations = self._generate(
            prompts,
            max_tokens=self.max_gen_toks,
            temperature=0.0,
            top_p=1.0,
            generation_kwargs=generation_kwargs,
            allow_per_request_sampling_overrides=False,
        )
        return self._maybe_normalize_math(generations, requests)
