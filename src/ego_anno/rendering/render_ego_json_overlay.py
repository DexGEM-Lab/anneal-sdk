"""Backward-compatibility shim for ``anneal.rendering.render_ego_json_overlay``."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_existing = sys.modules.get("anneal")
if _existing is None or not hasattr(_existing, "__path__"):
    _src_root = Path(__file__).resolve().parents[2]
    _pkg_dir = _src_root / "anneal"
    _spec = importlib.util.spec_from_file_location(
        "anneal",
        _pkg_dir / "__init__.py",
        submodule_search_locations=[str(_pkg_dir)],
    )
    assert _spec is not None and _spec.loader is not None
    _pkg = importlib.util.module_from_spec(_spec)
    sys.modules["anneal"] = _pkg
    _spec.loader.exec_module(_pkg)

_target = importlib.import_module("anneal.rendering.render_ego_json_overlay")
for _k, _v in _target.__dict__.items():
    if _k not in {"__name__", "__package__", "__loader__", "__spec__"}:
        globals()[_k] = _v
if __name__ in sys.modules:
    sys.modules[__name__] = _target
