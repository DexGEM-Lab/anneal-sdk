"""Backward-compatibility shim for ``anneal.rendering``."""

from .._compat import alias_module

alias_module(__name__, "anneal.rendering", globals())
