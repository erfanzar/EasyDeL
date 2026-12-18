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

"""Lazy-import module infrastructure and package-availability helper."""

import importlib
import importlib.util
import os
import typing as tp
from itertools import chain
from types import ModuleType

BACKENDS_T = frozenset[str]
IMPORT_STRUCTURE_T = dict[BACKENDS_T, dict[str, set[str]]]

_SAFE_DUNDER_ATTRS = frozenset({"__class__", "__doc__", "__module__", "__name__", "__qualname__"})


class DummyObject(type):
    """Metaclass for placeholder classes whose required optional backends are missing."""

    def _missing_backend_message(cls) -> str:
        backends = getattr(cls, "_backends", ())
        names = backends if isinstance(backends, str) else ", ".join(str(b) for b in backends)
        return f"{cls.__name__} requires missing optional backend(s): {names}."

    def __getattribute__(cls, name: str) -> tp.Any:
        if name.startswith("_") or name in _SAFE_DUNDER_ATTRS:
            return super().__getattribute__(name)
        raise ImportError(cls._missing_backend_message())

    def __call__(cls, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        del args, kwargs
        raise ImportError(cls._missing_backend_message())


class LazyModule(ModuleType):
    """``ModuleType`` subclass deferring submodule imports until first attribute access."""

    def __init__(
        self,
        name: str,
        module_file: str,
        import_structure: IMPORT_STRUCTURE_T,
        module_spec: importlib.machinery.ModuleSpec | None = None,
        extra_objects: dict[str, object] | None = None,
    ):
        """Initialize a lazy module from a flat or backend-gated ``import_structure``."""
        super().__init__(name)
        self._backend_import_structure = import_structure
        self._object_missing_backend: dict[str, tuple[str, ...]] = {}
        self._modules: set[str] = set()
        self._class_to_module: dict[str, str] = {}
        self.__all__: list[tp.Any] = []

        is_backend_gated = any(isinstance(k, frozenset) for k in import_structure)
        groups = import_structure.items() if is_backend_gated else [(frozenset(), import_structure)]
        flat_structure: dict[str, list[str]] = {}

        for backends, module_map in groups:
            self._modules.update(module_map.keys())
            missing = tuple(sorted(b for b in backends if not is_package_available(b)))
            for mod_name, symbols in module_map.items():
                for symbol in symbols:
                    self._class_to_module[symbol] = mod_name
                    if missing:
                        self._object_missing_backend[symbol] = missing
                if is_backend_gated:
                    flat_structure.setdefault(mod_name, []).extend(symbols)
            self.__all__.extend(list(module_map.keys()) + list(chain(*module_map.values())))

        self.__file__ = module_file
        self.__spec__ = module_spec
        self.__path__ = [os.path.dirname(module_file)]
        self._objects = {} if extra_objects is None else extra_objects
        self._name = name
        self._import_structure = flat_structure if is_backend_gated else import_structure

    def __dir__(self) -> list[str]:
        result = list(super().__dir__())
        for attr in self.__all__:
            if attr not in result:
                result.append(attr)
        return result

    def __getattr__(self, name: str) -> tp.Any:
        if name in self._objects:
            return self._objects[name]
        if name in self._object_missing_backend:
            missing_backends = self._object_missing_backend[name]
            value: tp.Any = DummyObject(name, (), {"_backends": missing_backends, "__module__": self.__name__})
        elif name in self._class_to_module:
            value = getattr(self._get_module(self._class_to_module[name]), name)
        elif name in self._modules:
            value = self._get_module(name)
        else:
            raise AttributeError(f"module {self.__name__} has no attribute {name}")
        setattr(self, name, value)
        return value

    def _get_module(self, module_name: str) -> ModuleType:
        try:
            return importlib.import_module("." + module_name, self.__name__)
        except Exception as e:
            raise RuntimeError(
                f"Failed to import {self.__name__}.{module_name} because of the following error (look up to see its"
                f" traceback):\n{e}"
            ) from e

    def __reduce__(self):
        return (
            self.__class__,
            (self._name, self.__file__, self._backend_import_structure, self.__spec__, self._objects),
        )


def is_package_available(package_name: str) -> bool:
    """Return ``True`` if a module spec exists for ``package_name`` (dashes normalized to underscores)."""
    return importlib.util.find_spec(package_name.replace("-", "_")) is not None
