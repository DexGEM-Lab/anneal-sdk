"""Backward-compatibility shim for ``anneal.transport``."""

from ._compat import alias_module

alias_module(__name__, "anneal.transport", globals())
