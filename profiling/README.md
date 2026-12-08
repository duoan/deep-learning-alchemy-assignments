# Model profiling

This module contains the `dl-alchemy`-specific profiling launchers built on
[`trainxray`](https://github.com/duoan/trainxray). Kernel implementations live
separately in [../kernels/](../kernels/README.md).

## External CUPTI capture & flamegraph workbench

Run external CUPTI capture via `trainxray` around `profiling.model`:

```bash
uv run trainxray capture --layers --cpu-rate 10 \
  --output results/profiling/my-capture -- \
  uv run python -m profiling.model --external --batch-size 8 --steps 40
```

Open the generated `timeline.html` directly in a browser, or serve the capture
locally for instant 1-click handoff to Perfetto (`ui.perfetto.dev`):

```bash
uv run trainxray serve results/profiling/my-capture
```

Use `--operators` for exact eager module/ATen/kernel attribution or
`--provenance` for compiled FX/Inductor source origins. See the
[`trainxray` documentation](https://github.com/duoan/trainxray) for details on
aligned hierarchy, flight mode, and Perfetto export.

## Profile real model training with `torch.profiler`

```bash
uv run python -m profiling.model
```

This calls `train()` on existing local DCLM token files using `CONFIG` in
`profiling/model.py`. You can also enable `torch.profiler` directly in any
`TrainConfig`:

```python
TrainConfig(
    profile=True,
    profile_wait_steps=1,
    profile_warmup_steps=1,
    profile_active_steps=3,
    profile_detailed=False,
    profile_with_stack=False,
)
```

For `launch_training_jobs(..., local=True)`, `TrainConfig.cupti_profile`
defaults to `None` and `TrainConfig.cupti_mode` defaults to `"flight"` (online
aggregation + bounded ring-buffer flight recorder + live Trackio streaming into
`dl-alchemy-profile`).

## Synthetic compute benchmark

```bash
uv run python -m profiling.benchmark --batch-size 8
uv run python -m profiling.benchmark --batch-size 8 --compile
```

Backfill any existing capture or benchmark directory to Trackio/W&B:

```bash
TRACKIO_DIR="$PWD/cache/trackio" uv run trainxray publish \
  --metrics-project dl-alchemy-profile results/profiling/my-capture
```
