"""Project profiling tools, retaining Python's standard profile API.

cProfile imports profile._Utils and the public CPU-profiler entry points. Load
those from this interpreter's standard library without importing training/CUDA.
"""

import importlib.util as _util
import sys as _sys
import sysconfig as _sysconfig
from pathlib import Path as _Path

_spec = _util.spec_from_file_location(
    "_dl_alchemy_stdlib_profile", _Path(_sysconfig.get_path("stdlib")) / "profile.py"
)
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot locate the standard-library profile module.")
_stdlib_profile = _util.module_from_spec(_spec)
_sys.modules[_spec.name] = _stdlib_profile
_spec.loader.exec_module(_stdlib_profile)
Profile = _stdlib_profile.Profile
run = _stdlib_profile.run
runctx = _stdlib_profile.runctx
_Utils = _stdlib_profile._Utils
__all__ = ["Profile", "run", "runctx"]
