# External CUPTI Capture Implementation Plan

> **For agentic workers:** Use parallel independent implementation for the native collector and Python orchestration, followed by requesting-code-review and full verification.

**Goal:** Implement the user's selected priority: continuous external CUPTI activity capture, with no changes inside train.py.

**Architecture:** A CUDA_INJECTION64_PATH shared library uses the installed CUDA 13 CUPTI SDK. Preallocated bounded buffers are handed from CUPTI callbacks to a background worker; the worker parses and writes per-PID JSONL. Python builds/launches the library, validates capture health, exports Chrome/Perfetto JSON and summaries after training exits.

**Paper:** https://arxiv.org/html/2606.20374v2, sections 4.3 and appendix A. This is a local adaptation of the decoupled capture path, not an implementation of the full ARGUS cluster platform or its overhead guarantee.

## Contracts

- Native source: profile/cupti_native/collector.cpp. Python interface: profile/cupti.py.
- Native output: events-<PID>.jsonl and status-<PID>.json in DL_ALCHEMY_CUPTI_DIR.
- Event fields: kind, name, start_ns, end_ns, pid; GPU records also device/context/stream/correlation; API records tid/correlation; memory records bytes/copy_kind when available.
- Native kinds: kernel, memcpy, memset, driver, synchronization; optional runtime.
- Environment: DL_ALCHEMY_CUPTI_TARGET_PID (capture only this PID), DL_ALCHEMY_CUPTI_FLUSH_MS, DL_ALCHEMY_CUPTI_BUFFER_MB, DL_ALCHEMY_CUPTI_POOL_BUFFERS.
- Status: initialized, cupti_version, records_written, dropped_records, buffer_starvation, parse_errors, error, finished. Any loss/error is explicitly reported, not silently treated as a complete trace.
- Allocation, parsing, JSON serialization, and disk writes stay outside buffer callbacks. Bound memory; expose saturation counters.
- No cudaDeviceSynchronize in collection. Periodic CUPTI flush is handled by a control thread; force-flush and worker drain at normal exit. Crash/SIGKILL can leave incomplete captures.
- Disable PyTorch profiler for these captures; do not mix subscribers.
- Export aligns CPU/GPU nanosecond timestamps, keeps streams separate, counts interval unions rather than summing nested durations, reports kernel p50/p99 and CPU synchronization/GPU overlap.
- Build uses existing compiler and SDK; no driver/Toolkit/system upgrades. Preserve all existing work and the user's prefetch rollback.

## Tasks

- [x] Native collector: compile, inject, capture kernel/memory/API activities, drain safely and emit explicit status.
- [x] Python CLI and tests: SDK discovery/build, capture command, health validation, trace export and per-stream summary.
- [x] Add an external-capture mode to profile/model.py without changing train.py.
- [x] Run standalone GPU smoke, real d8 training capture, saturation/error tests, paired no-profiler overhead experiment.
- [x] Update usage and limitations, review, run full tests/Pyright/Ruff/diff checks; leave uncommitted.


## Verification

- Formal CLI build and live GPU smoke passed with CUDA 13.0 SDK/driver595.99/RTX5070Ti.
- Real d8/DCLM 40-step external capture exported 42,516 records (21,454 kernels), with zero dropped records/starvation/parse errors.
- Native saturation test exposed drops explicitly; mismatched target PID skipped helper processes.
- Three alternating real-data d8 batch8 seq1024 A/B pairs gave median0.49% overhead (range0.35–0.66%), after warmup and outside export/init. Exact workload/results are in results/benchmarks/cupti-overhead/.
- Fresh review found and verified fixes for failed-manifest re-export, quadratic sync overlap analysis, and cancellation leaving a workload alive.
- Full verification: 111 tests and 58 subtests passed, Pyright0 errors, Ruff/diff checks passed; one existing anyio pytest deprecation warning remains.
- train.py was not modified by this feature; the prefetch rollback remains intact.


## Module ownership update

At the user's request, all profiling source/docs/launchers now live under profile/.
The actual training launcher is profile.model, the optional PyTorch integration
is profile.pytorch, and the CUPTI CLI is profile.cupti. kernels/ retains only kernel
implementation work. A thin standard-library compatibility entry preserves
cProfile and python -m profile; Ruff marks profile as first-party explicitly.
