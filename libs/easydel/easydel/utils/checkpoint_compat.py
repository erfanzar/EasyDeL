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

"""Backwards-compatibility adapters for pre-SpectraX EasyDeL checkpoints.

Rewrites legacy collection prefixes (``params`` / bare trees), legacy leaf names
(``.kernel``/``.embedding``/``.scale`` -> ``.weight``), missing tied ``lm_head``
weights, and pre-existing native config defaults.
"""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

logger = get_logger(__name__)

LEGACY_LEAF_RENAMES: dict[str, str] = {"kernel": "weight", "embedding": "weight", "scale": "weight"}
LEGACY_COLLECTION_RENAMES: dict[str, str] = {"params": "parameters"}


def legacy_checkpoint_key_aliases(key: str) -> tuple[str, ...]:
    """Return ordered legacy dotted key aliases for restoring pre-SpectraX optimizer checkpoints."""
    parts = tuple(part for part in key.split(".") if part)
    if not parts:
        return ()

    collection_variants: set[tuple[str, ...]] = {parts}
    for idx, part in enumerate(parts):
        if part == "parameters":
            collection_variants.add(parts[:idx] + parts[idx + 1 :])
            collection_variants.add((*parts[:idx], "params", *parts[idx + 1 :]))
        elif part == "params":
            collection_variants.add((*parts[:idx], "parameters", *parts[idx + 1 :]))

    def with_value_suffix(candidate: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
        return (candidate,) if (candidate and candidate[-1] == "value") else (candidate, (*candidate, "value"))

    aliases: list[tuple[str, ...]] = []
    for variant in collection_variants:
        aliases.extend(with_value_suffix(variant))
        for idx, part in enumerate(variant):
            if part == "weight":
                for legacy_leaf in LEGACY_LEAF_RENAMES:
                    aliases.extend(with_value_suffix((*variant[:idx], legacy_leaf, *variant[idx + 1 :])))

    original = ".".join(parts)
    ordered = {alias: None for p in aliases if (alias := ".".join(p)) and alias != original}
    return tuple(ordered)


def adapt_legacy_checkpoint_collections(
    flat_state: dict[tuple[tp.Any, ...], tp.Any], required_keys: set[tuple[tp.Any, ...]]
) -> dict[tuple[tp.Any, ...], tp.Any]:
    """Reconcile pre-SpectraX ``params`` or unprefixed keys with ``required_keys`` collections."""
    if not flat_state or not required_keys:
        return flat_state
    known_collections = {k[0] for k in required_keys if isinstance(k, tuple) and k}
    if not known_collections:
        return flat_state

    rename_map = {old: new for old, new in LEGACY_COLLECTION_RENAMES.items() if new in known_collections}
    target_collection = "parameters" if "parameters" in known_collections else next(iter(known_collections))

    adapted: dict[tuple[tp.Any, ...], tp.Any] = {}
    rename_count = wrap_count = 0
    for key, value in flat_state.items():
        if not isinstance(key, tuple) or not key:
            adapted[key] = value
        elif key[0] in rename_map:
            adapted[(rename_map[key[0]], *key[1:])] = value
            rename_count += 1
        elif key[0] in known_collections:
            adapted[key] = value
        else:
            adapted[(target_collection, *key)] = value
            wrap_count += 1

    if wrap_count:
        logger.info(
            f"Legacy checkpoint missing collection prefix on {wrap_count} key(s); "
            f"wrapping under {target_collection!r} for backward compatibility."
        )
    if rename_count:
        renames_preview = ", ".join(f"{a!r}->{b!r}" for a, b in sorted(rename_map.items()))
        logger.info(f"Legacy checkpoint collection rename: {renames_preview} ({rename_count} key(s)).")
    return adapted


def rename_legacy_checkpoint_leaves(
    flat_state: dict[tuple[tp.Any, ...], tp.Any],
    known_keys: tp.AbstractSet[tuple[tp.Any, ...]] | None = None,
) -> dict[tuple[tp.Any, ...], tp.Any]:
    """Rename legacy ``.kernel``/``.embedding``/``.scale`` leaves to ``.weight`` unless declared in ``known_keys``."""
    renamed: dict[tuple[tp.Any, ...], tp.Any] = {}
    legacy_count = kept_current = 0
    collisions: list[tuple[tp.Any, ...]] = []

    def _model_declares(key: tuple) -> bool:
        return bool(known_keys) and (key in known_keys or (len(key) > 1 and key[1:] in known_keys))

    for key, value in flat_state.items():
        if isinstance(key, tuple) and key and (new_last := LEGACY_LEAF_RENAMES.get(str(key[-1]))) is not None:
            if _model_declares(key):
                renamed[key] = value
                kept_current += 1
                continue
            new_key = (*key[:-1], new_last)
            if new_key != key:
                if new_key in renamed or new_key in flat_state:
                    collisions.append(new_key)
                legacy_count += 1
            renamed[new_key] = value
            continue
        if key not in renamed:
            renamed[key] = value

    if legacy_count:
        logger.info(
            f"Renamed {legacy_count} legacy .kernel/.embedding/.scale checkpoint "
            "leaves to .weight for backward compatibility."
        )
    if kept_current:
        logger.debug(f"Kept {kept_current} leaf/leaves whose name the model declares as-is (no legacy rename).")
    if collisions:
        preview = ", ".join("/".join(str(p) for p in k) for k in collisions[:5])
        suffix = f" (+{len(collisions) - 5} more)" if len(collisions) > 5 else ""
        logger.warning(
            f"Legacy checkpoint contained both new- and old-style leaves for: {preview}{suffix}. Old-style values won."
        )
    return renamed


def _leaf_shape(leaf: tp.Any) -> tuple[int, ...] | None:
    shape = getattr(leaf, "shape", None)
    if shape is None and hasattr(leaf, "value"):
        shape = getattr(leaf.value, "shape", None)
    return None if shape is None else tuple(int(dim) for dim in shape)


def _is_lm_head_weight_key(key: tuple[tp.Any, ...], lm_head_names: tuple[str, ...]) -> bool:
    return len(key) >= 3 and str(key[0]) == "parameters" and str(key[-1]) == "weight" and str(key[-2]) in lm_head_names


def _embedding_candidate_score(key: tuple[tp.Any, ...]) -> int:
    joined = "/".join(str(part).lower() for part in key)
    preferred = (
        "embed_tokens",
        "token_embedding",
        "word_embeddings",
        "wte",
        "language_model/embed",
        "text_model/embed",
    )
    score = sum(8 for term in preferred if term in joined)
    if "embed" in joined or "embedding" in joined:
        score += 2
    if any(term in joined for term in ("vision", "image", "patch")):
        score -= 6
    return score


def materialize_tied_lm_head_from_embeddings(
    flat_state: dict[tuple[tp.Any, ...], tp.Any],
    required_leaves: dict[tuple[tp.Any, ...], tp.Any],
    *,
    tie_word_embeddings: bool,
    lm_head_names: tuple[str, ...] = ("lm_head",),
) -> dict[tuple[tp.Any, ...], tp.Any]:
    """Fill missing tied ``lm_head.weight`` leaves from a shape-matching token embedding leaf."""
    if not tie_word_embeddings or not flat_state or not required_leaves:
        return flat_state

    missing_targets = [
        key for key in required_leaves if _is_lm_head_weight_key(key, lm_head_names) and key not in flat_state
    ]
    if not missing_targets:
        return flat_state

    candidates: list[tuple[int, tuple[tp.Any, ...], tp.Any, tuple[int, ...]]] = []
    for key, value in flat_state.items():
        if not isinstance(key, tuple) or len(key) < 3 or str(key[0]) != "parameters" or str(key[-1]) != "weight":
            continue
        score = _embedding_candidate_score(key)
        if score > 0 and (shape := _leaf_shape(value)) is not None:
            candidates.append((score, key, value, shape))
    if not candidates:
        return flat_state

    materialized = dict(flat_state)
    filled: list[tuple[tuple[tp.Any, ...], tuple[tp.Any, ...], bool]] = []
    for target_key in missing_targets:
        target_shape = _leaf_shape(required_leaves[target_key])
        if target_shape is None or len(target_shape) != 2:
            continue
        ranked_matches = [
            (score, src_key, src_val, src_shape != target_shape)
            for score, src_key, src_val, src_shape in candidates
            if src_shape == target_shape or src_shape == tuple(reversed(target_shape))
        ]
        if not ranked_matches:
            continue
        _score, src_key, src_val, needs_transpose = max(ranked_matches, key=lambda item: item[0])
        materialized[target_key] = src_val.T if needs_transpose else src_val
        filled.append((target_key, src_key, needs_transpose))

    if filled:
        preview = ", ".join(
            f"{'/'.join(str(p) for p in target)} <- {'/'.join(str(p) for p in source)}{'.T' if transposed else ''}"
            for target, source, transposed in filled[:3]
        )
        suffix = f" (+{len(filled) - 3} more)" if len(filled) > 3 else ""
        logger.info(f"Materialized {len(filled)} tied lm_head weight leaf/leaves from embeddings: {preview}{suffix}.")
        return materialized
    return flat_state


def apply_legacy_native_config_defaults(config: tp.Any, config_path: tp.Any) -> None:
    """Apply ``_legacy_native_defaults`` recursively when loading an older EasyDeL-native ``config.json``."""
    from transformers import PretrainedConfig

    from easydel.infra.base_config import EasyDeLBaseConfig

    try:
        raw, _ = EasyDeLBaseConfig.get_config_dict(config_path)
    except Exception as exc:
        logger.debug(f"Could not read raw config for legacy defaults ({exc}).")
        return

    def _apply(cfg: tp.Any, raw_cfg: dict[str, tp.Any], where: str) -> None:
        for key, value in (getattr(type(cfg), "_legacy_native_defaults", None) or {}).items():
            current = getattr(cfg, key, value)
            if key in raw_cfg or current == value:
                continue
            setattr(cfg, key, value)
            logger.warning(
                f"Native checkpoint config{where} predates `{key}`; keeping its original behaviour "
                f"`{key}={value!r}`. If this checkpoint was converted from Hugging Face weights, "
                f"pass config_kwargs={{{key!r}: {current!r}}} or stamp that value into its "
                "config.json (metadata only, no weight rewrite)."
            )
        for name, sub in vars(cfg).items():
            if isinstance(sub, PretrainedConfig) and isinstance(raw_cfg.get(name), dict):
                _apply(sub, raw_cfg[name], f"{where}.{name}")

    _apply(config, raw, "")


__all__ = [
    "LEGACY_COLLECTION_RENAMES",
    "LEGACY_LEAF_RENAMES",
    "adapt_legacy_checkpoint_collections",
    "apply_legacy_native_config_defaults",
    "legacy_checkpoint_key_aliases",
    "materialize_tied_lm_head_from_embeddings",
    "rename_legacy_checkpoint_leaves",
]
