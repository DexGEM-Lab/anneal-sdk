"""Backward-compatibility CLI entry point delegating to ``anneal``."""

from __future__ import annotations

import importlib

from ._compat import ensure_anneal_package

ensure_anneal_package()
main = importlib.import_module("anneal.cli").main

if __name__ == "__main__":
    raise SystemExit(main())
