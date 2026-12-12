"""Backward-compatibility shim for ``anneal.e2e``."""

from ._compat import alias_module

alias_module(__name__, "anneal.e2e", globals())
