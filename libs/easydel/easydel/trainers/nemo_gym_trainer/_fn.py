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
"""Helpers, collators, and JSONL loader for NeMo Gym GRPO training."""

from __future__ import annotations

import io
import json
import typing as tp
from pathlib import Path

import numpy as np
from eformer.paths import UniversalPath, ePath

from easydel.data.transforms.base import Transform

_REMOTE_PREFIXES = ("gs://", "s3://", "http://", "https://", "az://")


def _environment_reward_func(
    completions: tp.Sequence[object], *, environment_rewards: tp.Sequence[object] | None = None, **_: object
) -> list[float]:
    if environment_rewards is None:
        return [0.0 for _ in completions]
    return [0.0 if r is None else float(r) for r in environment_rewards]


def _coerce_reward(reward: object) -> float:
    return 0.0 if reward is None else float(reward)


def _unwrap_str_or_bytes(value: object) -> object:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes | bytearray):
        return value.decode()
    return value


def _decode_json_if_needed(value: object) -> object:
    value = _unwrap_str_or_bytes(value)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def _decode_json_container_if_needed(value: object) -> object:
    value = _unwrap_str_or_bytes(value)
    if isinstance(value, str) and (s := value.strip()).startswith(("{", "[")):
        try:
            parsed = json.loads(s)
        except (TypeError, ValueError):
            return value
        if isinstance(parsed, dict | list):
            return parsed
    return value


def _as_mapping(value: object) -> dict[str, object]:
    if value is None or (value := _decode_json_if_needed(value)) is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if callable(dump := getattr(value, "model_dump", None)):
        dumped = dump()
        return dict(dumped) if isinstance(dumped, dict) else {"value": dumped}
    return {"value": value}


def _get_from_mapping_or_object(value: object, key: str, default: object = None) -> object:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _normalize_step_result(step_result: object) -> tuple[object, float, bool, bool, dict[str, object]]:
    """Normalize Gymnasium/NeMo tuple, dict, or object step results to ``(obs, reward, term, trunc, info)``."""
    if isinstance(step_result, tuple):
        if len(step_result) == 5:
            obs, rew, term, trunc, info = step_result
            return obs, _coerce_reward(rew), bool(term), bool(trunc), _as_mapping(info)
        if len(step_result) == 4:
            obs, rew, done, info = step_result
            return obs, _coerce_reward(rew), bool(done), False, _as_mapping(info)
        raise ValueError(
            f"Expected a 4-tuple or 5-tuple environment step result, got tuple of length {len(step_result)}."
        )

    if isinstance(step_result, dict):
        rew = step_result.get("reward")
        if rew is None:
            rew = step_result.get("env_reward", 0.0)
        info = step_result.get("info")
        info_d = {} if info is None else (info if isinstance(info, dict) else {"value": info})
        if "num_turns" in step_result:
            info_d = {**info_d, "num_turns": step_result["num_turns"]}
        return (
            step_result.get("observation", step_result.get("response", "")),
            _coerce_reward(rew),
            bool(step_result.get("terminated", step_result.get("done", False))),
            bool(step_result.get("truncated", False)),
            info_d,
        )

    return (
        _get_from_mapping_or_object(step_result, "observation", ""),
        _coerce_reward(_get_from_mapping_or_object(step_result, "reward", 0.0)),
        bool(_get_from_mapping_or_object(step_result, "terminated", False)),
        bool(_get_from_mapping_or_object(step_result, "truncated", False)),
        _as_mapping(_get_from_mapping_or_object(step_result, "info", {})),
    )


class _NeMoGymPreprocessTransform(Transform):
    """Wrap GRPO preprocessing while preserving NeMo ``metadata_key`` and ``agent_ref_key``."""

    def __init__(self, base_transform: Transform, *, metadata_key: str, agent_ref_key: str) -> None:
        self._base_transform = base_transform
        self._metadata_key = metadata_key
        self._agent_ref_key = agent_ref_key

    def __call__(self, example: dict[str, tp.Any]) -> dict[str, tp.Any]:
        result = self._base_transform(example)
        if isinstance(result, dict):
            for key in (self._metadata_key, self._agent_ref_key):
                if key in example and key not in result and example[key] is not None:
                    result[key] = example[key]
        return result

    def __repr__(self) -> str:
        return (
            f"_NeMoGymPreprocessTransform(base={self._base_transform!r}, "
            f"metadata_key={self._metadata_key!r}, agent_ref_key={self._agent_ref_key!r})"
        )


class _SidechannelCollatorBase:
    def __init__(
        self, base_collator: tp.Callable[..., dict[str, tp.Any]], *, metadata_key: str, agent_ref_key: str
    ) -> None:
        self._base_collator = base_collator
        self._sidechannel_keys = (metadata_key, agent_ref_key)


class _NeMoGymGrainCollator(_SidechannelCollatorBase):
    """Wrap GRPO Grain collator so NeMo sidechannels bypass numeric coercion."""

    def __call__(self, feature: dict[str, tp.Any]) -> dict[str, tp.Any]:
        saved = {k: feature[k] for k in self._sidechannel_keys if k in feature and feature[k] is not None}
        if not saved:
            return self._base_collator(feature)
        batch = self._base_collator({k: v for k, v in feature.items() if k not in saved})
        batch.update(saved)
        return batch


class _NeMoGymTFDSCollator(_SidechannelCollatorBase):
    """Wrap GRPO TFDS collator so NeMo sidechannels remain Python lists."""

    def __call__(self, features: list[dict[str, tp.Any]]) -> dict[str, tp.Any]:
        saved: dict[str, list[tp.Any]] = {}
        for k in self._sidechannel_keys:
            vals = [f.get(k) for f in features]
            if any(v is not None for v in vals):
                saved[k] = vals
        if not saved:
            return self._base_collator(features)
        batch = self._base_collator([{k: v for k, v in f.items() if k not in saved} for f in features])
        batch.update(saved)
        return batch


def _schema_signature(value: object) -> object:
    if value is None:
        return None
    for cls, tag in ((bool, "bool"), (int, "int"), (float, "float"), (str, "str")):
        if isinstance(value, cls):
            return tag
    if isinstance(value, dict):
        return ("dict", tuple(sorted((str(k), _schema_signature(v)) for k, v in value.items())))
    if isinstance(value, list):
        return ("list", tuple(dict.fromkeys(_schema_signature(v) for v in value)))
    return type(value).__name__


def _values_have_incompatible_schemas(values: tp.Sequence[object]) -> bool:
    non_null = [v for v in values if v is not None]
    if len(non_null) <= 1:
        return False
    types = {type(v) for v in non_null}
    if len(types) > 1 and not (types <= {int, float}):
        return True
    if isinstance(non_null[0], dict):
        key_types: dict[str, object] = {}
        for item in non_null:
            assert isinstance(item, dict)
            for k, v in item.items():
                if (sig := _schema_signature(v)) is None:
                    continue
                if (prev := key_types.get(k)) is None:
                    key_types[k] = sig
                elif prev != sig and not ({prev, sig} <= {"int", "float"}):
                    return True
    elif isinstance(non_null[0], list) and len({_schema_signature(v) for v in non_null}) > 1:
        elem_dicts = [e for row in non_null for e in row if isinstance(e, dict)]
        return bool(elem_dicts) and _values_have_incompatible_schemas(elem_dicts)
    return False


def _normalize_heterogeneous_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if not rows:
        return rows
    normalized = [dict(r) for r in rows]
    if _values_have_incompatible_schemas([r.get("agent_ref") for r in normalized]):
        for r in normalized:
            if (ref := r.get("agent_ref")) is not None and not isinstance(ref, str):
                r["agent_ref"] = json.dumps(ref, sort_keys=True)
    prompts = [r.get("prompt") for r in normalized]
    if _values_have_incompatible_schemas(prompts):
        if any(isinstance(p, list) for p in prompts):
            for r in normalized:
                p = r.get("prompt")
                if isinstance(p, str):
                    r["prompt"] = [{"role": "user", "content": p}]
                elif isinstance(p, list):
                    r["prompt"] = [
                        {
                            str(k): v if (isinstance(v, str) or v is None) else json.dumps(v, sort_keys=True)
                            for k, v in m.items()
                        }
                        if isinstance(m, dict)
                        else {"role": "user", "content": str(m)}
                        for m in p
                    ]
        else:
            for r in normalized:
                if (p := r.get("prompt")) is not None and not isinstance(p, str):
                    r["prompt"] = json.dumps(p, sort_keys=True)
    return normalized


def _iter_jsonl_lines(path: str | Path | UniversalPath) -> tp.Iterator[str]:
    if isinstance(path, Path):
        with path.open("r", encoding="utf-8") as h:
            yield from h
        return
    raw_str = str(path)
    if not raw_str.startswith(_REMOTE_PREFIXES) and (lp := Path(raw_str)).exists():
        with lp.open("r", encoding="utf-8") as h:
            yield from h
        return
    task_path = path if isinstance(path, UniversalPath) else ePath(path)
    yield from io.StringIO(task_path.read_text())


def load_nemo_gym_jsonl(path: str | Path | UniversalPath) -> object:
    """Load a NeMo Gym JSONL task file into a ``Dataset`` (or list of row dicts if ``datasets`` absent)."""
    rows: list[dict[str, object]] = []
    for idx, line in enumerate(_iter_jsonl_lines(path)):
        if not (stripped := line.strip()):
            continue
        item = json.loads(stripped)
        prompt = item.get("prompt")
        if prompt is None:
            params = item.get("responses_create_params", {})
            inp = params.get("input") if isinstance(params, dict) else None
            prompt = inp if inp is not None else str(idx)
        rows.append({"prompt": prompt, "metadata": json.dumps(item), "agent_ref": item.get("agent_ref")})
    try:
        from datasets import Dataset
    except ImportError:
        return rows
    rows = _normalize_heterogeneous_rows(rows)
    try:
        return Dataset.from_list(rows)
    except Exception:
        return Dataset.from_list(
            [
                {
                    "prompt": r["prompt"] if isinstance(r["prompt"], str) else json.dumps(r["prompt"], sort_keys=True),
                    "metadata": r["metadata"],
                    "agent_ref": None
                    if r["agent_ref"] is None
                    else (
                        r["agent_ref"] if isinstance(r["agent_ref"], str) else json.dumps(r["agent_ref"], sort_keys=True)
                    ),
                }
                for r in rows
            ]
        )
