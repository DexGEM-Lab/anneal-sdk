"""Backward-compatibility shim for ``anneal.media``."""

from ._compat import alias_module

alias_module(__name__, "anneal.media", globals())
