"""Carry torch.compile caches across machines that start with an empty disk.

Inductor caches compiled graphs on local disk, which a Modal container loses
when it exits. A run saves its cache artifacts as one file per setup under a
persistent directory, and the next run with the same setup loads them before
compiling. Inductor still checks its own keys on every lookup, so a stale or
mismatched file only costs a recompile, never a wrong result.

Inductor's cache directory itself stays local: it takes file locks, which a
volume shared by concurrent containers does not provide.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch


def artifact_path(root: str | Path, setup: Mapping[str, object]) -> Path:
    """Return the file for a setup on this torch build and GPU model."""
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    identity = dict(setup, torch=torch.__version__, device=device)
    serialized = json.dumps(identity, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    return Path(root) / f"{digest}.bin"


def _keys(info: torch.compiler.CacheInfo) -> set[str]:
    return {f"{kind}/{key}" for kind, keys in info.artifacts.items() for key in keys}


class CompileCache:
    """Load a setup's saved artifacts now; later save them if anything is new."""

    def __init__(self, root: str | Path, setup: Mapping[str, object]) -> None:
        self.path = artifact_path(root, setup)
        self.known: set[str] = set()
        if self.path.exists():
            try:
                info = torch.compiler.load_cache_artifacts(self.path.read_bytes())
            except Exception as error:  # A bad file must not stop training.
                print(f"Ignoring compile cache {self.path}: {error}")
            else:
                # Loading reports only artifacts this process had not seen, so
                # an earlier run in the same process hides part of the file;
                # what that run recorded it has already saved.
                self.known = (set() if info is None else _keys(info)) | self._held()
                print(f"Loaded compile cache {self.path}")

    @staticmethod
    def _held() -> set[str]:
        saved = torch.compiler.save_cache_artifacts()
        return set() if saved is None else _keys(saved[1])

    def save(self) -> bool:
        """Write every artifact this process holds; skip if none is new."""
        saved = torch.compiler.save_cache_artifacts()
        if saved is None:
            return False
        data, info = saved
        keys = _keys(info)
        if keys <= self.known:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent runs with the same setup may save at once; the last
        # complete file wins.
        temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(self.path)
        self.known = keys
        print(f"Saved compile cache {self.path}")
        return True
