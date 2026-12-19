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
from ..esurge.engine.bootstrap import normalize_attn_mechanism_value
from ..esurge.engine.chat_templating import merge_stop_sequences, normalize_stop_sequences
from ..esurge.utils import truncate_tokens
from ._math_utils import extract_numeric_math_answer, normalize_math_generation, normalize_number_candidate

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
    return getattr(instance, "args", getattr(instance, "arguments", instance))


def _callable_params(fn: Any) -> tuple[frozenset[str], bool] | None:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    return frozenset(params), any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _trim_stop_sequences(text: str, stop: list[str]) -> str:
    idxs = [idx for s in stop if s and (idx := text.find(s)) != -1]
    return text[: min(idxs)] if idxs else text


def _fallback_maybe_truncate(
    prompt_token_ids: list[int],
    *,
    max_gen_toks: int,
    max_model_len: int | None,
    side: str = "left",
    verbose: bool = False,
) -> tuple[list[int], int]:
    del verbose
    req_max = max(1, int(max_gen_toks))
    if max_model_len is None:
        return list(prompt_token_ids), req_max
    model_limit = max(1, int(max_model_len))
    req_max = min(req_max, model_limit)
    truncated, _ = truncate_tokens(list(prompt_token_ids), max(model_limit - req_max, 0), side)
    return list(truncated), req_max


def _postprocess_generation_text(generation: str, stop: list[str] | str | None, think_end_token: str | None) -> str:
    if think_end_token:
        _, sep, visible = generation.partition(think_end_token)
        if sep:
            generation = visible
    return _trim_stop_sequences(generation, normalize_stop_sequences(stop))


def _strip_empty_reasoning_scaffold(
    rendered_prompt: str, think_start_token: str | None, think_end_token: str | None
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
    return rendered_prompt[: matches[-1].start()] + rendered_prompt[matches[-1].end() :] if matches else rendered_prompt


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
        if (lo := value.strip().lower()) in {"1", "true", "yes", "y", "on"}:
            return True
        if lo in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def _coerce_sampling_params_template(
    sampling_params: SamplingParams | collections.abc.Mapping[str, Any] | None,
) -> tuple[SamplingParams | None, frozenset[str]]:
    if sampling_params is None:
        return None, frozenset()
    from easydel.inference.sampling_params import SamplingParams

    init_fields = {f.name for f in dataclass_fields(SamplingParams) if f.init}
    if isinstance(sampling_params, SamplingParams):
        default_max = SamplingParams().max_tokens
        explicit = frozenset(
            n for n in init_fields if not (n == "max_tokens" and sampling_params.max_tokens == default_max)
        )
        return sampling_params.clone(), explicit
    if isinstance(sampling_params, collections.abc.Mapping):
        return SamplingParams(**dict(sampling_params)), frozenset(
            str(k) for k in sampling_params if str(k) in init_fields
        )
    raise TypeError("`sampling_params` must be a SamplingParams instance or a mapping of SamplingParams kwargs.")


def _get_rolling_token_windows(
    token_list: list[int], *, prefix_token: int, max_seq_len: int, context_len: int
) -> Iterable[tuple[list[int], list[int]]]:
    """Port of ``lm_eval.utils.get_rolling_token_windows``."""
    if not token_list:
        return
    if not (1 <= context_len <= max_seq_len):
        raise ValueError(f"context_len must be in [1, {max_seq_len}], got {context_len}")
    pred_len, first_len = max_seq_len - context_len + 1, min(max_seq_len, len(token_list))
    yield [prefix_token, *token_list[: first_len - 1]], token_list[:first_len]
    predicted = first_len
    while predicted < len(token_list):
        win_pred = min(len(token_list) - predicted, pred_len)
        end = predicted + win_pred
        yield token_list[end - max_seq_len - 1 : end - 1], token_list[end - win_pred : end]
        predicted += win_pred


def _make_disjoint_window(context: list[int], continuation: list[int]) -> tuple[list[int], list[int]]:
    """Port of ``lm_eval.utils.make_disjoint_window``."""
    return (context[: len(context) - (len(continuation) - 1)], continuation) if continuation else (context, continuation)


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
        self.hard_max_new_tokens, self.ignore_benchmark_eos_flags = (
            bool(hard_max_new_tokens),
            bool(ignore_benchmark_eos_flags),
        )
        self.chat_template_args = dict(chat_template_args or {})
        self.enable_thinking = bool(self.chat_template_args.pop("enable_thinking", enable_thinking))
        self.think_start_token = (
            think_start_token if think_start_token is not None else getattr(surge, "think_start_token", None)
        )
        self.think_end_token = (
            think_end_token if think_end_token is not None else getattr(surge, "think_end_token", None)
        )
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
        self._scoring_model = self._scoring_logits_fn = self._decode_params = self._chat_template_params = None
        self._chat_template_sig_resolved = self._decode_sig_resolved = self.setup_complete = False
        self._setup()

    def _setup(self):
        if not self.setup_complete:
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
        if any(
            (normalize_attn_mechanism_value(getattr(text_cfg, a, None)) or "") in _PAGED_ATTN_MECHANISMS
            for a in ("attn_mechanism", "decode_attn_mechanism")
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

        default_max = self.max_gen_toks if max_tokens is None else max_tokens
        default_top_p = self.top_p if top_p is None else top_p
        default_temp = self.temperature if temperature is None else temperature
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
            else:
                req_max = default_max if (self.hard_max_new_tokens or raw_max is None) else raw_max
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
                "stop": normalize_stop_sequences(stops),
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                "n": 1,
            }
            if tpl:
                sp_kw.update(
                    {fn: getattr(forced, fn) for fn in sp_fields if fn in self._sampling_params_template_fields}
                )
                sp_kw.update(max_tokens=int(req_max), n=1, stop=merge_stop_sequences(sp_kw.get("stop"), stops))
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
            rids = [f"{_DEFAULT_REQUEST_ID_PREFIX}-{uuid.uuid4().hex}" for _ in idxs]
            results = self.surge.generate(
                prompts=[prep_prompts[i] for i in idxs], sampling_params=sp, request_id=rids, use_tqdm=False
            )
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
            if (name := getattr(inst, "task_name", None)) and any(h in name.lower() for h in self.math_answer_task_hints)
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
        return (
            getattr(self.tokenizer, "name_or_path", None)
            or getattr(self.tokenizer, "tokenizer_name", None)
            or self.tokenizer.__class__.__name__
        )

    def apply_chat_template(self, messages, add_generation_prompt: bool):
        """Apply tokenizer chat template (or plain role/content fallback)."""
        if not hasattr(self.tokenizer, "apply_chat_template"):
            lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in (messages or [])]
            return "\n".join([*lines, "assistant:"] if add_generation_prompt else lines)

        template_fn = self.tokenizer.apply_chat_template
        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
        if not self._chat_template_sig_resolved:
            self._chat_template_params, self._chat_template_sig_resolved = _callable_params(template_fn), True

        added_via_varkw = False
        if self._chat_template_params is not None:
            names, has_varkw = self._chat_template_params
            if "continue_final_message" in names:
                template_kwargs["continue_final_message"] = not add_generation_prompt
            if "enable_thinking" in names or has_varkw:
                template_kwargs["enable_thinking"] = self.enable_thinking
                added_via_varkw = "enable_thinking" not in names
        template_kwargs.update(self.chat_template_args)
        try:
            rendered = template_fn(messages, **template_kwargs)
        except TypeError as exc:
            if added_via_varkw and "enable_thinking" not in self.chat_template_args and "enable_thinking" in str(exc):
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
        return (
            _strip_empty_reasoning_scaffold(rendered, self.think_start_token, self.think_end_token)
            if not self.enable_thinking
            else rendered
        )

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs):
        try:
            return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens), **kwargs)
        except TypeError:
            return self.tokenizer.encode(string)

    def tok_decode(
        self, tokens, *, skip_special_tokens: bool = False, spaces_between_special_tokens: bool | None = None
    ):
        if not self._decode_sig_resolved:
            self._decode_params, self._decode_sig_resolved = _callable_params(self.tokenizer.decode), True
        names = self._decode_params[0] if self._decode_params is not None else frozenset()
        kw: dict[str, Any] = {}
        if "skip_special_tokens" in names:
            kw["skip_special_tokens"] = skip_special_tokens
        if spaces_between_special_tokens is not None and "spaces_between_special_tokens" in names:
            kw["spaces_between_special_tokens"] = spaces_between_special_tokens
        try:
            return self.tokenizer.decode(tokens, **kw)
        except TypeError:
            return self.tokenizer.decode(tokens)

    @property
    def prefix_token_id(self) -> int:
        if (bos := _first_token_id(getattr(self.tokenizer, "bos_token_id", None))) is not None:
            return bos
        return eos if (eos := self.eot_token_id) is not None else 0

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        if not context:
            raise ValueError("Context cannot be empty for _encode_pair; use prefix_token_id path instead.")
        if (n_spaces := len(context) - len(context.rstrip())) > 0:
            context, continuation = context[:-n_spaces], context[-n_spaces:] + continuation
        whole_enc = [int(t) for t in self.tok_encode(context + continuation)]
        context_enc = [int(t) for t in self.tok_encode(context)]
        continuation_enc = whole_enc[len(context_enc) :]
        if self.add_bos_token and (bos_id := _first_token_id(getattr(self.tokenizer, "bos_token_id", None))) is not None:
            if not context_enc or context_enc[0] != bos_id:
                context_enc = [bos_id, *context_enc]
        return context_enc, continuation_enc

    def _loglikelihood_token_ids(
        self, context_token_ids: list[list[int]], continuation_token_ids: list[list[int]]
    ) -> list[tuple[float, bool]]:
        if self.model is None:
            raise RuntimeError("Scoring model is not available on the eSurge engine (missing `surge.runner.model`).")
        if len(context_token_ids) != len(continuation_token_ids):
            raise ValueError("context_token_ids and continuation_token_ids must have the same length")

        eos_id = _first_token_id(getattr(self.tokenizer, "eos_token_id", None))
        bos_id = _first_token_id(getattr(self.tokenizer, "bos_token_id", None))
        pad_id = _first_token_id(getattr(self.tokenizer, "pad_token_id", None))
        pad_id = pad_id if pad_id is not None else (eos_id if eos_id is not None else 0)
        fallback_prefix = bos_id if bos_id is not None else (eos_id if eos_id is not None else pad_id)

        scored: list[tuple[int, list[int], list[int], int, int]] = []
        for idx, (ctx, cont) in enumerate(zip(context_token_ids, continuation_token_ids, strict=False)):
            ctx_ids = [int(t) for t in (ctx or [])] or [fallback_prefix]
            cont_ids = [int(t) for t in (cont or [])]
            if len(cont_ids) > self.max_length:
                raise ValueError(
                    f"Continuation is too long for scoring (len={len(cont_ids)}) with max_length={self.max_length}."
                )
            if (drop := len(ctx_ids) + len(cont_ids) - (self.max_length + 1)) > 0:
                if drop >= len(ctx_ids):
                    raise ValueError(
                        "Context truncation would drop the entire context; "
                        f"got ctx={len(ctx_ids)}, cont={len(cont_ids)}, max_length={self.max_length}."
                    )
                ctx_ids = ctx_ids[drop:]
            if cont_ids:
                full = ctx_ids + cont_ids
                if len(full) >= 2:
                    scored.append((idx, full[:-1], full[1:], len(ctx_ids), len(cont_ids)))

        results: list[tuple[float, bool]] = [(0.0, True) for _ in context_token_ids]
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
        pos, start = jnp.arange(padded_len)[None, :], (jnp.asarray([x[3] for x in scored]) - 1)[:, None]
        score_mask = (pos >= start) & (pos < start + jnp.asarray([x[4] for x in scored])[:, None]) & attention_mask_jax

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
                encoded.append(
                    (cont_enc[:1], cont_enc[1:])
                    if cont_enc and self.prefix_token_id == cont_enc[0]
                    else ([self.prefix_token_id], cont_enc)
                )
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
            if not (args := _extract_instance_args(instance)):
                continue
            seq = args[0]
            token_ids = [int(t) for t in seq] if isinstance(seq, list) else self.tok_encode(str(seq))
            for ctx, cont in _get_rolling_token_windows(
                token_ids, prefix_token=prefix, max_seq_len=max_seq_len, context_len=1
            ):
                windows.append((req_idx, *_make_disjoint_window(ctx, cont)))

        totals = [0.0] * len(instances)
        for chunk in _chunked(windows, self._batch_size):
            scores = self._loglikelihood_token_ids([w[1] for w in chunk], [w[2] for w in chunk])
            for (req_idx, _, _), (ll, _) in zip(chunk, scores, strict=False):
                totals[req_idx] += float(ll)
        return totals

    def greedy_until(self, requests, disable_tqdm: bool = False):
        """Generate completions using deterministic greedy decoding."""
        del disable_tqdm
        prompts, generation_kwargs = self._parse_instances(requests)
        return self._maybe_normalize_math(
            self._generate(
                prompts,
                max_tokens=self.max_gen_toks,
                temperature=0.0,
                top_p=1.0,
                generation_kwargs=generation_kwargs,
                allow_per_request_sampling_overrides=False,
            ),
            requests,
        )
