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

"""Tokenizer loading helpers with compatibility subfolder fallback."""

from __future__ import annotations

import os
import typing as tp

from eformer.loggings import get_logger

logger = get_logger(__name__)

COMPAT_TOKENIZER_SUBFOLDERS: tuple[str, ...] = ("tokenizer-compat",)

_FATAL_HUB_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "GatedRepoError",
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
    }
)


def _is_fatal_hub_error(exc: BaseException) -> bool:
    """Return True when retrying a subfolder cannot succeed (missing/gated repo or bad revision)."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in _FATAL_HUB_ERROR_NAMES:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def load_tokenizer(
    pretrained_model_name_or_path: str | os.PathLike[str],
    /,
    *args: tp.Any,
    **kwargs: tp.Any,
) -> tp.Any:
    """Load a Hugging Face tokenizer, falling back to ``tokenizer-compat/`` when needed.

    Calls ``transformers.AutoTokenizer.from_pretrained`` with the caller's exact
    arguments. When loading the repository root fails (for example, models that
    ship a custom remote-code tokenizer at the root requiring
    ``trust_remote_code=True`` or optional dependencies such as ``xgrammar``
    while placing a standard ``tokenizers``-compatible bundle under
    ``tokenizer-compat/``) and no explicit ``subfolder`` was specified, this
    retries with each entry in :data:`COMPAT_TOKENIZER_SUBFOLDERS`. If fallback
    also fails, the original exception is re-raised verbatim.

    Args:
        pretrained_model_name_or_path: Hugging Face Hub repo ID or local
            directory path.
        *args: Positional arguments forwarded to
            ``AutoTokenizer.from_pretrained``.
        **kwargs: Keyword arguments forwarded to
            ``AutoTokenizer.from_pretrained``.

    Returns:
        The loaded Hugging Face tokenizer instance.
    """
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
    except (ValueError, OSError, ImportError) as original_exc:
        explicit_subfolder = kwargs.get("subfolder")
        if explicit_subfolder or _is_fatal_hub_error(original_exc):
            raise

        path_str = os.fspath(pretrained_model_name_or_path)
        is_local_dir = os.path.isdir(path_str)
        for subfolder in COMPAT_TOKENIZER_SUBFOLDERS:
            if is_local_dir and not os.path.isdir(os.path.join(path_str, subfolder)):
                continue
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["subfolder"] = subfolder
            # Compat bundles contain standard HF tokenizer files and never need
            # remote code execution (and disabling it avoids optional-import traps
            # in root custom tokenizer scripts).
            fallback_kwargs["trust_remote_code"] = False
            try:
                tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, *args, **fallback_kwargs)
            except Exception:
                continue
            logger.info(
                "Root tokenizer load failed for %r (%s); loaded standard tokenizer from subfolder %r.",
                path_str,
                type(original_exc).__name__,
                subfolder,
            )
            return tokenizer
        raise
