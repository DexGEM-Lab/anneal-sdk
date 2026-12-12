"""Backward-compatibility shim for the canonical ``anneal`` package."""

from __future__ import annotations

from ._compat import ensure_anneal_package

_anneal = ensure_anneal_package()
__all__ = list(_anneal.__all__)
__version__ = _anneal.__version__

for _name in __all__:
    globals()[_name] = getattr(_anneal, _name)
del _name
