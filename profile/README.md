# Model profiling

This module owns real-training profiling, external CUPTI capture, trace reports,
and compute benchmarks. Kernel implementations live separately in [../kernels/](../kernels/README.md).

## Model/operator/kernel analysis

Use `capture --operators` for exact eager module/ATen/kernel relationships, shapes
and source stacks; use `capture --provenance` to retain compiled/fused source
origins. Both include the aligned hierarchy and CPU sampler. These are diagnostic
modes with different execution/overhead from normal compiled profiling.
[Commands, analysis workflow, evidence and limits](ANALYSIS.md).

## Aligned hierarchy and CPU stacks

```bash
uv run python -m profile.cupti capture --layers --cpu-rate 10 -- \
  python -m profile.model --external --batch-size 8 --steps 40
```

Open the resulting `timeline.html` directly in a browser, or serve the capture
locally for instant 1-click handoff to Perfetto (`ui.perfetto.dev`):

```bash
uv run python -m profile.cupti serve results/profiling/my-capture
```

Each export writes both a compact native Perfetto binary trace (`trace.pftrace.gz`,
with explicit track ordering, CPU→GPU launch flow arrows, GPU concurrency counters,
and native `PerfSample` CPU callstacks for Perfetto's built-in flamegraph) and the
offline **GPU & CPU Flamegraph Workbench** (`timeline.html`), while keeping
`trace.json` for external tools.

The workbench opens into a synchronized **Multi-Flamegraph** workspace with a top
**Step Straggler Strip** (highlighting slow outlier steps against steady-state
median/MAD, with a 1-click **Steady-state** filter that excludes Step 0
compilation spikes). Each flamegraph pane can switch between:

- **GPU Model → Kernel**: `Phase → nn.Module → ATen/Inductor Op → CUDA Kernel`
  weighted by GPU duration.
- **CPU Python Stacks**: root-to-leaf `py-spy` callstacks with a **GPU idle gaps
  only** filter to isolate Python work running while the GPU is idle.
- **Host & CUDA API**: CPU framework dispatch, runtime/driver launches, and
  synchronization overhead.
- **Diff (Step A → B)**: diverging red/blue comparison between any two steps
  (defaulting to median steady-state step vs. slowest straggler).

Switch between **Flamegraphs**, **Split**, and **Timeline** views in the top bar,
or click **Open in Perfetto ↗** to send either the full `trace.pftrace.gz` or the
active step scope directly to `ui.perfetto.dev`. Click any flamegraph frame or
timeline slice to inspect module paths, tensor shapes, FX source origins, and
kernel log-duration density in the right inspector.

Keyboard and mouse shortcuts work across both **Flamegraphs** and **Timeline**:
`W`/`S` (or `+`/`-`) zoom in/out, `A`/`D` (or `←`/`→`) pan left/right, `F` fits
the selected frame or slice, `0`/`R` resets the view, `↑`/`↓` moves to
parent/child flamegraph frames, `,`/`.` moves to sibling frames or adjacent
timeline slices, `[`/`]` switches the active flamegraph pane, `1`/`2`/`3`
switches between Flamegraphs / Split / Timeline views, `/` focuses search, `Q`
toggles the inspector, `Esc` clears selection, and `?` toggles shortcut help.
Drag horizontally to pan, double-click a frame to fit, Ctrl+wheel (or plain
wheel when unclipped) to zoom, and Shift+wheel to pan. Typing in inputs never
triggers shortcuts.

Layers are opt-in. The standard training loop has lightweight boundary hooks;
when disabled they perform no CUDA operations. GPU phases use asynchronous CUDA
events plus CUPTI correlation IDs. CPU stacks come from external nonblocking
`py-spy` dumps (install separately with `uv tool install py-spy` if unavailable).
The target grants inspection to its own wrapper process using scoped `prctl`;
system ptrace policy is unchanged. CPU calibration and sampling uncertainty are
reported separately. This is local single-process diagnosis, not a cluster service.

## Continuous external CUPTI capture

For continuous CUDA activity capture without adding training-loop hooks:

```bash
uv run python -m profile.cupti capture -- \
  python -m profile.model --external --batch-size 8 --steps 40
```

This builds a small native injection library against the installed CUPTI SDK,
collects through bounded buffers/background workers, and exports a Perfetto JSON
trace plus per-stream kernel p50/p99 and GPU-gap statistics. The PyTorch profiler
is disabled for this path. [Setup, limits, health checks and measured overhead](CUPTI.md).

## Profile real model training with torch.profiler

```bash
uv run python -m profile.model
```

This calls the real `train()` entry point on existing local DCLM token files,
using the real data batches, forward/backward, optimizer, scheduler, and validation.
It runs d8, batch 2, 5 optimizer steps, 16 training sequences and 8 validation
sequences. It disables W&B and model/checkpoint saving. Edit `CONFIG` in
`profile/model.py` for the model and batch size you actually train.
It requires the local dataset from `gpu/README.md`; no downloads happen automatically.

For any existing training/Modal launcher, enable the same capture in its config:

```python
TrainConfig(
    # ...your existing model, data, and training settings...
    profile=True,
    profile_wait_steps=1,
    profile_warmup_steps=1,
    profile_active_steps=3,
    profile_detailed=False,  # Set True for tensor shapes and memory events.
    profile_with_stack=False,  # Set True for operator source stacks.
)
```

The profiler is disabled by default. Its lightweight mode records native CPU/CUDA
operator events without shape/memory/stack collection or manually inserted model
phase ranges. `train.py` only enters/exits the profiler context and advances it at
optimizer-step boundaries. Detailed options are explicit because they add overhead.
With those settings it waits one optimizer
step, warms up for one step, and records the next three steps once. All
micro-batches belong to their optimizer step. Resumed runs count from the start
of that invocation. Runs ending before collection starts produce no trace;
a partially completed active window is exported on exit. Stopping exactly after
wait + warmup can produce an empty trace: run at least one further step to capture
model operations (five steps for the complete default window). If training reuses a
completed model and skips the loop, it also skips profiling; choose a new run
or `force_run=True` when appropriate.

Outputs go to `<model_dir>/<run_name>-<config_hash>/profiler/<timestamp>/`:

- `step-N.trace.json`: Chrome/Perfetto trace with native CPU/CUDA operator activity
  from actual training, data transfer, and any evaluation in the capture window.
  Shapes/memory require `profile_detailed=True`; source stacks require
  `profile_with_stack=True`. No custom phase ranges are inserted in the model.
- `step-N.operators.txt`: CPU/CUDA operator timing tables (grouped by input shape
  only when detailed collection is enabled).

The dedicated local launcher writes under `results/profiling/training/`.
It follows the existing single-GPU `torch.compile` training path. Trace timings
include profiler overhead and should be used for attribution, not as a clean
throughput benchmark. Startup/model construction is outside the capture window;
background checkpoint disk I/O is not guaranteed to appear in the main-thread trace.

## Optional synthetic compute benchmark


From the repository root:

```bash
uv run python -m profile.benchmark
```

Defaults: d8, batch 2, sequence length 1024, mixed BF16 compute on CUDA,
3 warmup steps, 10 measured steps, 3 profiler steps. This reuses the actual model,
next-token loss, AdamW configuration, and gradient clipping on synthetic tokens.
The batch is deliberately small for an initial local GPU profile; match your
training batch before drawing optimization conclusions.

Compare eager and the compiled loss path used by single-GPU training:

```bash
uv run python -m profile.benchmark --batch-size 8
uv run python -m profile.benchmark --batch-size 8 --compile
```

Compilation happens during warmup, outside measurement. A CPU smoke test:

```bash
uv run python -m profile.benchmark --device cpu --precision fp32 \
  --model d4 --batch-size 1 --sequence-length 16 \
  --warmup 1 --measure-steps 1 --profile-steps 1
```

## Outputs

Each run creates a new directory under `results/profiling/`:

- `summary.json`: shape, model, device/software versions, precision, compile mode,
  mean step latency, token throughput, and CUDA peak allocated/reserved memory.
- `operators.txt`: the top operators by self CPU and CUDA time; add `--detailed`
  to collect shapes/memory and group operators by input shape.
- `trace.json`: Chrome/Perfetto trace with forward, backward, gradient clipping,
  optimizer, and step scopes. Open in a Chrome trace viewer or Perfetto.

`--output PATH` selects a new output directory; existing paths are never overwritten.
The latency/peak-memory measurement runs separately from profiler collection, whose
recording overhead can distort timings. Shapes and memory-event tracing are off
by default; `--detailed` opts into them. GPU work is synchronized at timing boundaries.
Reported tokens/s counts input tokens (batch x sequence length).

This is a synthetic compute profile, not an end-to-end training benchmark: data
loading, transfers from the data loader, evaluation, W&B, checkpoints, and learning
rate scheduling are excluded. CPU `--precision mp` executes FP32, matching the
project's autocast helper. Trace tables contain nested operator totals; do not add
parent and child times together to estimate a bottleneck's share.

Use these profiles to choose optimization targets. Attention forward/backward
and other kernel implementations belong in [../kernels/](../kernels/README.md).

## Initial RTX 5070 Ti baseline (2026-11-15)

Measured locally with PyTorch 2.14.1+cu130, CUDA 13.0, 4 CPU threads, d8,
batch 2, sequence length 1024, mixed BF16 compute, 5 warmup steps,
10 timed steps, and 3 separately captured profiler steps:

| Path | Mean step | Input tokens/s | Peak CUDA allocated | Peak CUDA reserved |
| --- | ---: | ---: | ---: | ---: |
| Eager | 14.182 ms | 144,405 | 1.236 GiB | 1.307 GiB |
| Compiled loss | 9.839 ms | 208,146 | 0.387 GiB | 0.961 GiB |

These short synthetic runs establish an initial baseline, not a general speedup
claim. Allocated and reserved peaks include warmed-up state/allocator or CUDA
Graph pools; they are not incremental per-step memory.

The trace confirms PyTorch's built-in Flash Attention forward/backward is already
running. Classifying only actual CUDA `kernel` events by name gives attention
about 9.8% of captured kernel duration in eager and 13.9% in compiled mode;
GEMM/CUTLASS names account for about 35.6% and 50.2%, respectively. These are
approximate name-based groups, excluding CPU gaps and memory-copy events.
They suggest measuring matrix multiplications and elementwise fusion alongside
attention before deciding which custom kernel to implement first.

Artifacts are in `results/profiling/rtx5070ti-d8-eager-final/` and
`results/profiling/rtx5070ti-d8-compiled-final/` (generated files are git-ignored).
Reproduce with `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `--warmup 5`, and optional
`--compile`; choose a fresh output directory each time.


## Package layout

- `model.py`: real-data training profiling launcher.
- `pytorch.py`: optional PyTorch profiler integration used by `train.py`.
- `cupti.py`, `cupti_native/`: external CUPTI build/capture/serve tools and native collector.
- `cupti_report.py`: offline trace export and GPU/kernel statistics.
- `perfetto_export.py`: compact Perfetto binary protobuf (`.pftrace.gz`) exporter with flows, counters, and native `PerfSample` stacks.
- `timeline.py`, `flamegraph_ui.py`, `timeline_theme.py`: offline multi-flamegraph, step-straggler, timeline, and Perfetto handoff workbench.
- `benchmark.py`: standalone synthetic compute benchmark.
- `tracking.py`: lightweight multi-backend (`trackio` / `wandb`) summary, per-step, table, and alert publisher.

## Metrics tracking (Trackio & W&B)

`profile.cupti capture` and `profile.benchmark` publish lightweight summaries
(config with local artifact paths, summary scalars, per-step time series, top
kernel/operator/module tables, and health/straggler alerts) to the dedicated
`dl-alchemy-profile` Trackio project by default:

```bash
TRACKIO_DIR="$PWD/cache/trackio" uv run trackio show --project dl-alchemy-profile
```

Switch to Weights & Biases with `--metrics-backend wandb`, or disable publishing
with `--metrics-backend none`. Backfill existing capture or benchmark
directories at any time (idempotent for Trackio):

```bash
uv run python -m profile.cupti publish results/profiling/compiled-d8-final
```

For `launch_training_jobs(..., local=True)` (e.g. `experiments/a1_basics/p1_hyperparameters.py --local`),
`TrainConfig.cupti_profile` defaults to `None` and `TrainConfig.cupti_mode` defaults to `"flight"`
(online aggregation + bounded ring-buffer flight recorder with anomaly-triggered trace dumps and live
Trackio streaming), so local CUDA runs of any length are profiled safely without unbounded raw trace
growth. Set `cupti_mode="full"` for exhaustive capture (bounded by `cupti_max_steps=500` unless
forced with `cupti_profile=True`), or `cupti_profile=False` to disable. Remote Modal runs keep CUPTI disabled.

The package name `profile` is also used by Python's standard library. The small
`__init__.py` compatibility entry re-exports the installed standard profiler API,
so `cProfile`, PyTorch compilation, and `python -m profile` continue working.
It imports no training, Torch, or CUDA code. Run project commands from the repo root.
