# Kernels Profiling Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create the user-requested `kernels/` folder with an attention placeholder and a runnable training-step profiler.

**Architecture:** Reuse TrainConfig, build_model, CausalLMTrainingLoss, and the existing optimizer. Profile synthetic tokens with PyTorch's built-in profiler; measure warmed-up step latency separately from trace collection.

**Tech Stack:** Python 3.10+, existing PyTorch/CUDA; no new dependencies.

**Spec:** User-approved scope: folder name corrected to `kernels`, attention placeholder only, add and run profiling before implementing kernels.

## Constraints and review focus

- Preserve normal training and the SDPA backend.
- Include forward, backward, clipping, and optimizer update; explicitly exclude data loading, evaluation, W&B, and checkpoint I/O.
- Warm up first, synchronize CUDA timing, and distinguish compiled/eager and profiler-overhead timings.
- Export a Chrome trace, operator tables, and JSON metadata under results/profiling/.
- Reject invalid counts, unavailable CUDA, and overwriting existing output.

## Task 1: Add a tested profiling entry point and kernel workspace

- [x] Write real CPU profiling artifact and input protection integration tests.
- [x] Run tests and confirm failure because kernels.profile does not exist.
- [x] Create kernels/__init__.py, kernels/attention.py (documentation-only placeholder), kernels/profile.py, and kernels/README.md.
- [x] Run CPU integration tests, then profile d8 on the RTX 5070 Ti.
- [x] Inspect artifacts and report bottlenecks without claiming kernel speedups.
- [x] Run full pytest, Ruff, Pyright, and diff checks; leave changes uncommitted.

Verification: 81 tests and 58 subtests passed; Pyright 0 errors; Ruff and diff checks passed. One existing anyio/pytest deprecation warning remains. Fresh review found no blocking issues; the compiled CUDA step marker was aligned with train.py.

## Task 2: User clarification — actual model training profiling

The user clarified they want PyTorch profiler integrated into actual model training.
The standalone synthetic benchmark is supplemental, not the main deliverable.

- [x] Add a failing real train() integration test with local token data.
- [x] Add optional TrainConfig profiling settings and bounded capture in train.py.
- [x] Add kernels/profiling.py and a real-data launcher gpu/profile_model.py.
- [x] Confirm the profiler leaves model updates unchanged in the CPU test.
- [x] Run real GPU training trace and full verification, then record output location.

Real-training verification: 82 tests and 58 subtests passed; full Pyright and Ruff passed. The RTX 5070 Ti d8 run used local DCLM token data through train(), exported CPU/CUDA model activity including 3,565 kernel events. Trace: results/profiling/training/model-d8-lr0.003-bs2-tok16.4K-dsnone-dclm-stop5-profile/profiler/20261115T200837712895Z/step-5.trace.json. Fresh review found no important defects; the short-run empty-window boundary is documented.
