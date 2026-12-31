# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for lazy RMSNorm executor configuration."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.cpu_ok
@pytest.mark.parametrize("gated", [False, True])
def test_rms_norm_builds_typed_cache_on_first_call(monkeypatch, tmp_path, gated):
    rms = import_module("ejkernel.modules.operations.rms_norm")
    monkeypatch.setattr(rms, "_EXECS", {})
    monkeypatch.setenv("EJKERNEL_PERSISTENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics")
    monkeypatch.setattr(rms.Executor, "__call__", lambda self, *a, **kw: self.chooser)
    if gated:
        chooser = rms.rms_norm_gated(object(), None, object())
        expected = rms.RMSNormGatedConfig
    else:
        chooser = rms.rms_norm(object())
        expected = rms.RMSNormConfig
    assert chooser.persistent.cfg_type is expected
    assert Path(chooser.persistent.path).parent == tmp_path
    assert chooser.policy.allow_heuristics is True
    assert chooser.policy.cache_miss_fallback == "heuristics"
