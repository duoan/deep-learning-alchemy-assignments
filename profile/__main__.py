"""Preserve the standard `python -m profile` CPU-profiler command."""

from . import _stdlib_profile

_stdlib_profile.main()
