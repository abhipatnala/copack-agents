"""Reusable backwards-compatible module alias meta-path finder (DRY across packages)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import Any, Mapping, Sequence


class _LegacyAliasLoader(importlib.abc.Loader):
    """Loads a canonical subpackage module and aliases it under its legacy flat path."""

    def __init__(self, package_name: str, alias_name: str, target_name: str) -> None:
        self.package_name = package_name
        self.alias_name = alias_name
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        del spec
        mod = importlib.import_module(self.target_name)
        sys.modules[self.alias_name] = mod
        pkg = sys.modules.get(self.package_name)
        if pkg is not None:
            setattr(pkg, self.alias_name.rsplit(".", 1)[-1], mod)
        return mod

    def exec_module(self, module: ModuleType) -> None:
        del module

    def get_code(self, fullname: str) -> Any:
        del fullname
        target_spec = importlib.util.find_spec(self.target_name)
        if (
            target_spec is not None
            and target_spec.loader is not None
            and hasattr(target_spec.loader, "get_code")
        ):
            return target_spec.loader.get_code(self.target_name)
        return None


class _LegacyAliasFinder(importlib.abc.MetaPathFinder):
    """Redirects legacy `<pkg>.<module>` imports to their canonical subpackages."""

    def __init__(self, package_name: str, alias_map: Mapping[str, str]) -> None:
        self.package_name = package_name
        self.alias_map = dict(alias_map)

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        del path, target
        target_name = self.alias_map.get(fullname)
        if target_name is None:
            return None
        target_spec = importlib.util.find_spec(target_name)
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_LegacyAliasLoader(self.package_name, fullname, target_name),
            origin=(target_spec.origin if target_spec is not None else None),
        )


def install_legacy_module_aliases(package_name: str, alias_map: Mapping[str, str]) -> None:
    """Idempotently install a legacy module alias finder for `package_name`."""
    for finder in sys.meta_path:
        if isinstance(finder, _LegacyAliasFinder) and finder.package_name == package_name:
            return
    sys.meta_path.insert(0, _LegacyAliasFinder(package_name, alias_map))


def resolve_legacy_attr(
    package_name: str,
    attr_name: str,
    alias_map: Mapping[str, str],
) -> ModuleType:
    """Resolve `from <pkg> import <legacy_mod>` via package-level `__getattr__`."""
    alias = f"{package_name}.{attr_name}"
    if alias in alias_map:
        return importlib.import_module(alias)
    raise AttributeError(f"module {package_name!r} has no attribute {attr_name!r}")
