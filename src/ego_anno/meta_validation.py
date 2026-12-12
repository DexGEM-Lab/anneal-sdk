"""Backward-compatibility shim for ``anneal.meta_validation``."""

from ._compat import alias_module

alias_module(__name__, "anneal.meta_validation", globals())
