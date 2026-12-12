"""Backward-compatibility shim for ``anneal.imu``."""

from ._compat import alias_module

alias_module(__name__, "anneal.imu", globals())
