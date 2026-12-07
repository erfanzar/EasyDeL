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

"""Verify top-level ``easydel/__init__.py`` static exports stay aligned with ``_import_structure``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_EASYDEL_INIT = Path(__file__).resolve().parents[2] / "easydel" / "__init__.py"


def _parse_easydel_init() -> tuple[dict[str, list[str]], set[str], set[str], list[str]]:
    tree = ast.parse(_EASYDEL_INIT.read_text(encoding="utf-8"))
    import_structure: dict[str, list[str]] | None = None
    tc_symbols: set[str] = set()
    tc_submodules: set[str] = set()
    static_all: list[str] | None = None

    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_import_structure"
        ):
            import_structure = ast.literal_eval(node.value)
        elif isinstance(node, ast.If):
            test = node.test
            is_type_checking = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            )
            if not is_type_checking:
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        name = alias.asname or alias.name
                        if stmt.module is None:
                            tc_submodules.add(name)
                        else:
                            tc_symbols.add(name)
                elif (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "__all__"
                ):
                    raw = ast.literal_eval(stmt.value)
                    assert isinstance(raw, (list, tuple))
                    static_all = list(raw)

    assert import_structure is not None, "_import_structure missing from easydel/__init__.py"
    assert static_all is not None, "static literal __all__ missing from TYPE_CHECKING in easydel/__init__.py"
    return import_structure, tc_symbols, tc_submodules, static_all


@pytest.mark.cpu_ok
def test_easydel_top_level_static_exports_match_import_structure() -> None:
    """PEP 561 type checkers need a static __all__ matching every lazy export in _import_structure."""
    import_structure, tc_symbols, tc_submodules, static_all = _parse_easydel_init()

    struct_symbols = {sym for syms in import_structure.values() for sym in syms}
    struct_submodules = {module.split(".")[0] for module in import_structure}

    assert struct_symbols - tc_symbols == set(), (
        f"Symbols in _import_structure missing from TYPE_CHECKING: {sorted(struct_symbols - tc_symbols)}"
    )
    assert tc_symbols - struct_symbols == set(), (
        f"Symbols in TYPE_CHECKING missing from _import_structure: {sorted(tc_symbols - struct_symbols)}"
    )
    assert struct_submodules - tc_submodules == set(), (
        f"Subpackages in _import_structure missing from TYPE_CHECKING: {sorted(struct_submodules - tc_submodules)}"
    )
    assert len(static_all) == len(set(static_all)), "Duplicate entries in static __all__"

    expected_all = {"__version__"} | struct_symbols | struct_submodules
    assert set(static_all) == expected_all, (
        f"Static __all__ drift — missing: {sorted(expected_all - set(static_all))}, "
        f"extra: {sorted(set(static_all) - expected_all)}"
    )
