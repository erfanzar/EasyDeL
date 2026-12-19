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

"""Verify top-level ``easydel/__init__.pyi`` PEP 561 exports stay aligned with runtime ``_import_structure``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_EASYDEL_DIR = Path(__file__).resolve().parents[2] / "easydel"
_EASYDEL_STUB = _EASYDEL_DIR / "__init__.pyi"


def _parse_easydel_stub() -> tuple[dict[str, str], set[str], set[str]]:
    tree = ast.parse(_EASYDEL_STUB.read_text(encoding="utf-8"))
    stub_symbol_modules: dict[str, str] = {}
    stub_submodules: set[str] = set()
    stub_ann_names: set[str] = set()

    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            assert stmt.level == 1, f"PEP 561 stub export must be package-relative (`from .<mod> import ...`): {stmt}"
            for alias in stmt.names:
                name = alias.asname or alias.name
                assert alias.asname == alias.name, (
                    f"PEP 561 stub export must be explicit (`{alias.name} as {alias.name}`)"
                )
                if stmt.module is None:
                    assert name not in stub_submodules, f"Duplicate subpackage export in __init__.pyi: {name}"
                    stub_submodules.add(name)
                else:
                    assert name not in stub_symbol_modules, (
                        f"Duplicate symbol export in __init__.pyi: {name} "
                        f"({stub_symbol_modules[name]!r} vs {stmt.module!r})"
                    )
                    stub_symbol_modules[name] = stmt.module
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            stub_ann_names.add(stmt.target.id)

    return stub_symbol_modules, stub_submodules, stub_ann_names


@pytest.mark.cpu_ok
def test_easydel_top_level_static_exports_match_import_structure() -> None:
    """PEP 561 stub ``__init__.pyi`` must match every lazy export in runtime ``easydel._import_structure``."""
    import easydel

    import_structure: dict[str, list[str]] = easydel._import_structure
    stub_symbol_modules, stub_submodules, stub_ann_names = _parse_easydel_stub()

    struct_symbol_modules: dict[str, str] = {}
    for module, syms in import_structure.items():
        for sym in syms:
            assert sym not in struct_symbol_modules, (
                f"Duplicate symbol across _import_structure: {sym} ({struct_symbol_modules[sym]!r} vs {module!r})"
            )
            struct_symbol_modules[sym] = module

    struct_symbols = set(struct_symbol_modules)
    stub_symbols = set(stub_symbol_modules)
    struct_submodules = {module.split(".")[0] for module in import_structure}

    assert struct_symbols - stub_symbols == set(), (
        f"Symbols in _import_structure missing from __init__.pyi: {sorted(struct_symbols - stub_symbols)}"
    )
    assert stub_symbols - struct_symbols == set(), (
        f"Symbols in __init__.pyi missing from _import_structure: {sorted(stub_symbols - struct_symbols)}"
    )
    mismatched_modules = {
        sym: (struct_symbol_modules[sym], stub_symbol_modules[sym])
        for sym in sorted(struct_symbols)
        if struct_symbol_modules[sym] != stub_symbol_modules[sym]
    }
    assert mismatched_modules == {}, (
        f"Symbols in __init__.pyi mapped to different modules than _import_structure: {mismatched_modules}"
    )
    assert struct_submodules - stub_submodules == set(), (
        f"Subpackages in _import_structure missing from __init__.pyi: {sorted(struct_submodules - stub_submodules)}"
    )
    assert stub_submodules - struct_submodules == set(), (
        f"Subpackages in __init__.pyi missing from _import_structure: {sorted(stub_submodules - struct_submodules)}"
    )
    assert "__version__" in stub_ann_names
    assert "_import_structure" in stub_ann_names
