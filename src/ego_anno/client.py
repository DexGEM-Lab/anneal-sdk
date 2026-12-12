"""Backward-compatibility shim for ``anneal.client``."""

from ._compat import alias_module

alias_module(__name__, "anneal.client", globals())
