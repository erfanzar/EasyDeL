"""Tests for load_tokenizer compatibility subfolder fallback."""

from __future__ import annotations

import pytest
import transformers
from easydel.utils.tokenizer_utils import load_tokenizer

pytestmark = pytest.mark.cpu_ok


def test_load_tokenizer_returns_root_tokenizer_without_retry(monkeypatch):
    calls: list[tuple[str, dict]] = []
    sentinel = object()

    def _fake_from_pretrained(path, *args, **kwargs):
        calls.append((path, dict(kwargs)))
        return sentinel

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)

    assert load_tokenizer("org/plain-model", trust_remote_code=False) is sentinel
    assert calls == [("org/plain-model", {"trust_remote_code": False})]


def test_load_tokenizer_falls_back_to_tokenizer_compat_subfolder(monkeypatch):
    calls: list[tuple[str, dict]] = []
    sentinel = object()

    def _fake_from_pretrained(path, *args, **kwargs):
        calls.append((path, dict(kwargs)))
        if kwargs.get("subfolder") == "tokenizer-compat":
            return sentinel
        raise ValueError("Couldn't instantiate the backend tokenizer")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)

    assert load_tokenizer("Qwen/Qwen4-35B-A3B", trust_remote_code=True) is sentinel
    assert calls == [
        ("Qwen/Qwen4-35B-A3B", {"trust_remote_code": True}),
        ("Qwen/Qwen4-35B-A3B", {"trust_remote_code": False, "subfolder": "tokenizer-compat"}),
    ]


def test_load_tokenizer_reraises_original_error_when_fallback_fails(monkeypatch):
    def _fake_from_pretrained(path, *args, **kwargs):
        if kwargs.get("subfolder") == "tokenizer-compat":
            raise OSError("subfolder missing")
        raise ValueError("original root failure")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)

    with pytest.raises(ValueError, match="original root failure"):
        load_tokenizer("org/broken-model")


def test_load_tokenizer_skips_fallback_when_subfolder_explicit_or_repo_missing(monkeypatch):
    calls: list[dict] = []

    class RepositoryNotFoundError(OSError):
        pass

    def _fake_from_pretrained(path, *args, **kwargs):
        calls.append(dict(kwargs))
        if kwargs.get("subfolder"):
            raise ValueError("bad explicit subfolder")
        raise RepositoryNotFoundError("404 repo not found")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)

    with pytest.raises(ValueError, match="bad explicit subfolder"):
        load_tokenizer("org/model", subfolder="custom")
    assert calls == [{"subfolder": "custom"}]

    calls.clear()
    with pytest.raises(RepositoryNotFoundError, match="404 repo not found"):
        load_tokenizer("org/missing")
    assert calls == [{}]


def test_load_tokenizer_checks_local_compat_directory_before_retrying(tmp_path, monkeypatch):
    calls: list[dict] = []

    def _fake_from_pretrained(path, *args, **kwargs):
        calls.append(dict(kwargs))
        if kwargs.get("subfolder") == "tokenizer-compat":
            return "compat-local"
        raise ImportError("missing optional dep")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)

    with pytest.raises(ImportError, match="missing optional dep"):
        load_tokenizer(tmp_path)
    assert calls == [{}]

    (tmp_path / "tokenizer-compat").mkdir()
    calls.clear()
    assert load_tokenizer(tmp_path) == "compat-local"
    assert calls == [{}, {"subfolder": "tokenizer-compat", "trust_remote_code": False}]
