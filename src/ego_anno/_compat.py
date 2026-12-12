"""Compatibility helpers mapping ``ego_anno.*`` onto the canonical ``anneal`` package."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def ensure_anneal_package() -> ModuleType:
    """Return the canonical ``anneal`` package even if a root ``anneal.py`` script is on sys.path."""
    existing = sys.modules.get("anneal")
    if existing is not None and hasattr(existing, "__path__"):
        return existing

    src_root = Path(__file__).resolve().parents[1]
    pkg_dir = src_root / "anneal"
    pkg_init = pkg_dir / "__init__.py"
    if not pkg_init.is_file():
        return importlib.import_module("anneal")

    spec = importlib.util.spec_from_file_location(
        "anneal",
        pkg_init,
        submodule_search_locations=[str(pkg_dir)],
    )
    if spec is None or spec.loader is None:
        return importlib.import_module("anneal")
    module = importlib.util.module_from_spec(spec)
    sys.modules["anneal"] = module
    spec.loader.exec_module(module)
    return module


def alias_module(ego_name: str, anneal_name: str, module_globals: dict[str, Any]) -> ModuleType:
    """Alias an ``ego_anno`` submodule onto its canonical ``anneal`` module.

    Supports both normal ``import ego_anno.foo`` (preserving object identity via
    ``sys.modules``) and direct file loading via ``importlib.util.spec_from_file_location``.
    """
    ensure_anneal_package()
    target = importlib.import_module(anneal_name)
    for key, value in target.__dict__.items():
        if key in {"__name__", "__package__", "__loader__", "__spec__"}:
            continue
        module_globals[key] = value
    if ego_name in sys.modules:
        sys.modules[ego_name] = target
    return target
