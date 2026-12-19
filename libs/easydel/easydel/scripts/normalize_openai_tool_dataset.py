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

"""Normalize OpenAI-style tool-calling datasets by decoding stringified JSON schema fields."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]


@dataclass
class NormalizationSummary:
    """Summary emitted to ``metadata.json`` after normalizing a dataset split."""

    source_dataset: str
    config_name: str
    split: str
    rows_seen: int = 0
    rows_written: int = 0
    decoded_json_strings: int = 0
    drop_incomplete_tool_call_rows: bool = False
    collapsed_adjacent_assistant_messages: bool = False
    empty_tool_rows_kept: bool = True
    stripped_system_tool_sections: bool = False
    qwen35_chat_template_reference: dict[str, Any] = field(default_factory=dict)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _maybe_decode_json_string(value: Any) -> tuple[Any, int]:
    if isinstance(value, str) and (text := value.strip()).startswith(("{", "[")):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(text), 1
    return value, 0


def _decode_key(mapping: Any, key: str) -> tuple[Any, int]:
    if not isinstance(mapping, dict) or key not in mapping:
        return mapping, 0
    decoded, count = _maybe_decode_json_string(mapping[key])
    return ({**mapping, key: decoded}, count) if count else (mapping, 0)


def _map_items(items: Any, fn: Callable[[Any], tuple[Any, int]]) -> tuple[Any, int]:
    items, total = _maybe_decode_json_string(items)
    if not isinstance(items, list):
        return items, total
    pairs = [fn(item) for item in items]
    return [p[0] for p in pairs], total + sum(p[1] for p in pairs)


def _normalize_function_holder(holder: Any, field_name: str) -> tuple[Any, int]:
    holder, total = _decode_key(holder, field_name)
    if isinstance(holder, dict) and isinstance(holder.get("function"), dict):
        function, count = _decode_key(holder["function"], field_name)
        if count:
            holder, total = {**holder, "function": function}, total + count
    return holder, total


def _normalize_message(message: Any) -> tuple[Any, int]:
    if not isinstance(message, dict):
        return message, 0
    total, normalized = 0, message
    if "tool_calls" in message:
        calls, count = _map_items(message["tool_calls"], lambda c: _normalize_function_holder(c, "arguments"))
        if count:
            normalized, total = {**normalized, "tool_calls": calls}, total + count
    if "function_call" in message:
        legacy, count = _normalize_function_holder(message["function_call"], "arguments")
        if count:
            normalized, total = {**normalized, "function_call": legacy}, total + count
    return normalized, total


def normalize_openai_tool_dataset_example(example: JsonObject) -> JsonObject:
    """Decode stringified JSON schema fields in one tool-calling row without mutating ``example``."""
    normalized, decoded = dict(example), 0
    if "messages" in normalized:
        normalized["messages"], count = _map_items(normalized["messages"], _normalize_message)
        decoded += count
    for key in ("tools", "functions"):
        if key in normalized:
            normalized[key], count = _map_items(normalized[key], lambda t: _normalize_function_holder(t, "parameters"))
            decoded += count
    normalized["_decoded_json_strings"] = decoded
    return normalized


def _iter_source_rows(
    source_dataset: str, config_name: str | None, split: str, *, token: str | None, streaming: bool, max_rows: int | None
) -> Iterator[JsonObject]:
    from datasets import load_dataset

    kw: dict[str, Any] = {"split": split, "token": token, "streaming": streaming}
    dataset = load_dataset(source_dataset, config_name, **kw) if config_name else load_dataset(source_dataset, **kw)
    for idx, row in enumerate(dataset):
        if max_rows is not None and idx >= max_rows:
            break
        yield dict(row)


def _valid_fn(fn: Any) -> bool:
    return (
        isinstance(fn, dict)
        and isinstance(fn.get("name"), str)
        and bool(fn["name"].strip())
        and isinstance(fn.get("arguments"), dict)
    )


def _has_incomplete_tool_calls(example: JsonObject) -> bool:
    """Return ``True`` if any tool/function call is malformed, unresolved, or paired with an orphan result."""
    if not isinstance(messages := example.get("messages", []), list):
        return True
    pending: set[str] = set()
    legacy_pending: str | None = None
    for message in messages:
        if not isinstance(message, dict) or not isinstance(calls := message.get("tool_calls") or [], list):
            return True
        for call in calls:
            if not isinstance(call, dict):
                return True
            cid = call.get("id")
            if not isinstance(cid, str) or not cid or cid in pending or not _valid_fn(call.get("function", call)):
                return True
            pending.add(cid)
        if (legacy := message.get("function_call")) is not None:
            if legacy_pending is not None or not _valid_fn(legacy):
                return True
            legacy_pending = legacy["name"]
        role = message.get("role")
        if role == "tool":
            if not isinstance(cid := message.get("tool_call_id"), str) or cid not in pending:
                return True
            pending.remove(cid)
        elif role == "function":
            if legacy_pending is None or message.get("name") != legacy_pending:
                return True
            legacy_pending = None
    return bool(pending) or legacy_pending is not None


def _write_jsonl_dataset(
    rows: Iterable[JsonObject],
    *,
    output_path: Path,
    converter: Callable[[JsonObject], JsonObject],
    source_dataset: str,
    config_name: str,
    split: str,
    drop_incomplete_tool_call_rows: bool = True,
) -> NormalizationSummary:
    summary = NormalizationSummary(
        source_dataset, config_name, split, drop_incomplete_tool_call_rows=drop_incomplete_tool_call_rows
    )
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            summary.rows_seen += 1
            normalized = converter(row)
            if isinstance(decoded := normalized.pop("_decoded_json_strings", 0), int):
                summary.decoded_json_strings += decoded
            if drop_incomplete_tool_call_rows and _has_incomplete_tool_calls(normalized):
                continue
            handle.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            summary.rows_written += 1
    return summary


def _load_json_dataset(jsonl_path: Path, split: str):
    from datasets import Dataset, load_dataset

    if jsonl_path.stat().st_size == 0:
        return Dataset.from_dict({}, split=split)
    return load_dataset("json", data_files={split: str(jsonl_path)}, split=split)


def _write_summary(path: Path, summary: NormalizationSummary) -> None:
    path.write_text(json.dumps(summary.__dict__, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OpenAI tool-dataset normalization."""
    p = argparse.ArgumentParser(description="Normalize OpenAI-style tool datasets by decoding JSON schema strings.")
    bo = argparse.BooleanOptionalAction
    p.add_argument("--source-dataset", default="erfanzar/Reasoning-and-calling")
    p.add_argument("--config-name", default="default")
    p.add_argument("--split", default="train")
    p.add_argument("--out", required=True, help="Output directory for jsonl, parquet, and metadata.json.")
    p.add_argument("--token", default=None, help="HF token for private dataset access or hub push.")
    p.add_argument("--max-rows", type=int, default=None, help="Optional cap for dry runs or spot checks.")
    p.add_argument("--streaming", action=bo, default=False, help="Stream source rows from HF.")
    p.add_argument("--drop-incomplete-tool-call-rows", action=bo, default=True, help="Drop malformed rows.")
    p.add_argument("--repo-id", default=None, help="Optional HF dataset repo to push to.")
    p.add_argument("--push-to-hub", action=bo, default=False, help="Push dataset and metadata.json to Hub.")
    p.add_argument("--private", action=bo, default=None, help="Privacy flag forwarded to push_to_hub.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Normalize a HuggingFace dataset split to JSONL + Parquet + ``metadata.json``."""
    args = parse_args(argv)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, parquet_path = out_dir / f"{args.split}.jsonl", out_dir / f"{args.split}.parquet"
    metadata_path = out_dir / "metadata.json"

    rows = _iter_source_rows(
        args.source_dataset,
        args.config_name,
        args.split,
        token=args.token,
        streaming=args.streaming,
        max_rows=args.max_rows,
    )
    summary = _write_jsonl_dataset(
        rows,
        output_path=jsonl_path,
        converter=normalize_openai_tool_dataset_example,
        source_dataset=args.source_dataset,
        config_name=args.config_name,
        split=args.split,
        drop_incomplete_tool_call_rows=args.drop_incomplete_tool_call_rows,
    )
    summary.qwen35_chat_template_reference["note"] = (
        "Stringified tool-call arguments and tool parameter schemas were decoded into JSON objects "
        "so the dataset can be used directly with the Qwen 3.5 chat template."
    )
    dataset = _load_json_dataset(jsonl_path, args.split)
    dataset.to_parquet(str(parquet_path))
    _write_summary(metadata_path, summary)

    if args.push_to_hub:
        if not args.repo_id:
            raise SystemExit("--push-to-hub requires --repo-id")
        push_kw: dict[str, Any] = {
            "token": args.token,
            **({"private": args.private} if args.private is not None else {}),
        }
        dataset.push_to_hub(args.repo_id, config_name=args.config_name, split=args.split, **push_kw)
        from huggingface_hub import HfApi

        api = HfApi(token=args.token)
        api.upload_file(
            path_or_fileobj=str(metadata_path),
            path_in_repo=metadata_path.name,
            repo_id=args.repo_id,
            repo_type="dataset",
        )
    print(_compact_json(summary.__dict__))


if __name__ == "__main__":
    main()
