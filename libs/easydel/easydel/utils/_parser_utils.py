# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dependency-light helpers shared by tool/reasoning parsers and serving utilities."""

from __future__ import annotations

import importlib.util
import os
import sys
import typing as tp
from types import ModuleType


def import_from_path(module_name: str, file_path: str | os.PathLike) -> ModuleType:
    """Load a Python plugin file, registering it in ``sys.modules`` before execution."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ModuleNotFoundError(f"No module named '{module_name}'")
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def is_list_of(
    value: object,
    typ: tp.Any,
    *,
    check: tp.Literal["first", "all"] = "first",
    raise_on_invalid_check: bool = True,
) -> bool:
    """Return whether ``value`` is a ``list`` whose first or all elements are instances of ``typ``."""
    if not isinstance(value, list):
        return False
    if check == "first":
        return not value or isinstance(value[0], typ)
    if check == "all":
        return all(isinstance(v, typ) for v in value)
    if raise_on_invalid_check:
        tp.assert_never(check)
    return False


def model_type_matches(mt: str, prefix: str) -> bool:
    """Return ``True`` when ``prefix`` matches ``mt`` at string-start or separator token boundaries."""
    if mt == prefix:
        return True
    if not prefix:
        return False
    idx = mt.find(prefix)
    while idx != -1:
        before_ok = idx == 0 or mt[idx - 1] in "_-./"
        end = idx + len(prefix)
        after_ok = end == len(mt) or mt[end] in "_-./" or mt[end].isdigit() or prefix[-1].isdigit()
        if before_ok and after_ok:
            return True
        idx = mt.find(prefix, idx + 1)
    return False


class BaseParserManager:
    """Shared class-level registry logic for tool and reasoning parser managers."""

    _registry_attr: tp.ClassVar[str]
    _base_parser_cls: tp.ClassVar[type]
    _name_list_check: tp.ClassVar[tp.Literal["first", "all"]] = "all"

    @classmethod
    def _registry(cls) -> dict[str, type]:
        return getattr(cls, cls._registry_attr)

    @classmethod
    def _register_module(cls, module: type, module_name: str | list[str] | None = None, force: bool = True) -> None:
        base_cls = cls._base_parser_cls
        if not issubclass(module, base_cls):
            raise TypeError(f"module must be subclass of {base_cls.__name__}, but got {type(module)}")
        names = (
            [module.__name__]
            if module_name is None
            else ([module_name] if isinstance(module_name, str) else module_name)
        )
        registry = cls._registry()
        for name in names:
            if not force and name in registry:
                raise KeyError(f"{name} is already registered at {registry[name].__module__}")
            registry[name] = module

    @classmethod
    def register_module(
        cls, name: str | list[str] | None = None, force: bool = True, module: type | None = None
    ) -> type | tp.Callable:
        """Register a parser class directly or as a class decorator."""
        if not isinstance(force, bool):
            raise TypeError(f"force must be a boolean, but got {type(force)}")
        if not (name is None or isinstance(name, str) or is_list_of(name, str, check=cls._name_list_check)):
            raise TypeError(f"name must be None, an instance of str, or a sequence of str, but got {type(name)}")
        if module is not None:
            cls._register_module(module=module, module_name=name, force=force)
            return module

        def _register(target: type) -> type:
            cls._register_module(module=target, module_name=name, force=force)
            return target

        return _register
