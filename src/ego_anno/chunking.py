"""Backward-compatibility shim for ``anneal.chunking``."""

from ._compat import alias_module

alias_module(__name__, "anneal.chunking", globals())
