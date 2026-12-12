"""Backward-compatibility shim for ``anneal.v2``."""

from ._compat import alias_module

alias_module(__name__, "anneal.v2", globals())
