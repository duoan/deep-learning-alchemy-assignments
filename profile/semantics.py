"""Opt-in training boundaries with asynchronous GPU markers, without torch.profiler."""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class TrainingTimeline:
    """Record submission spans and separately correlated GPU stream boundaries."""

    def __init__(self, device: Any):
        self.enabled = os.environ.get("DL_ALCHEMY_PROFILE_LAYERS") == "1"
        self.device = device
        self.handle = None
        self.active: dict[str, Any] | None = None
        self.step_record: dict[str, Any] | None = None
        self.sequence = 0
        self.pending: list[Any] = []
        self.library: Any = None
        if self.enabled:
            directory = Path(os.environ["DL_ALCHEMY_CUPTI_DIR"])
            self.handle = (directory / f"semantics-{os.getpid()}.jsonl").open("w")
            self.library = ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"])
            self.library.dl_alchemy_push.argtypes = [ctypes.c_uint64]
            self.library.dl_alchemy_push.restype = ctypes.c_int
            self.library.dl_alchemy_pop.restype = ctypes.c_int

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.end_step(incomplete=exc_type is not None)
        finally:
            if self.handle:
                self.handle.close()

    def _marker(self) -> int | None:
        import torch

        # Bound retained event objects. A saturated recorder reports missing markers
        # instead of blocking training or allowing memory to grow indefinitely.
        if len(self.pending) >= 4096:
            self.pending = [event for event in self.pending if not event.query()]
            if len(self.pending) >= 4096:
                return None
        self.sequence += 1
        marker = self.sequence
        if self.library.dl_alchemy_push(marker) != 0:
            return None
        try:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            self.pending.append(event)
        finally:
            result = self.library.dl_alchemy_pop()
        return marker if result == 0 else None

    def _begin(self, name: str, kind: str, step: int) -> dict[str, Any]:
        record = {
            "kind": kind,
            "name": name,
            "step": step,
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "start_ns": time.time_ns(),
            "begin_marker": self._marker(),
        }
        return record

    def _end(self, record: dict[str, Any], incomplete: bool = False):
        record["end_marker"] = None if incomplete else self._marker()
        record["end_ns"] = time.time_ns()
        record["incomplete"] = incomplete
        assert self.handle is not None
        self.handle.write(json.dumps(record) + "\n")

    def begin_step(self, step: int):
        if not self.enabled:
            return
        self.end_step()
        self.pending = [event for event in self.pending if not event.query()]
        self.step_record = self._begin(f"step {step}", "step", step)

    def phase(self, name: str):
        if not self.enabled or self.step_record is None:
            return
        if os.environ.get("DL_ALCHEMY_PROFILE_PROVENANCE") == "1":
            from profile.host_ops import set_host_phase

            set_host_phase(name)
        if self.active is not None:
            self._end(self.active)
        self.active = self._begin(name, "phase", self.step_record["step"])

    def end_step(self, incomplete: bool = False):
        if not self.enabled:
            return
        if os.environ.get("DL_ALCHEMY_PROFILE_PROVENANCE") == "1":
            from profile.host_ops import set_host_phase

            set_host_phase(None)
        if self.active is not None:
            self._end(self.active, incomplete)
            self.active = None
        if self.step_record is not None:
            self._end(self.step_record, incomplete)
            self.step_record = None
        if self.handle:
            self.handle.flush()
