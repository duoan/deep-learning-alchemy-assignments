# Fast local d4 testbed — design

Status: approved 2026-12-09.

## Intent

The course's experiments train d8 on 614M tokens: about 37 minutes per run on
the local RTX 5070 Ti even with compile, and a single problem needs 20–50 runs.
The goal is a testbed that answers the same kinds of questions locally in
rounds of about 10 minutes, so ideas can be screened before spending Modal time.

## Goals

- One run in under about 1.5 minutes on the 5070 Ti; 6–7 runs per 10 minutes.
- Same data, tokenizer, validation set, model code and trainer as the book, so
  results stay comparable with the book's d4 and d8 numbers.
- A first calibration round that fixes the default learning rate and measures
  the seed-to-seed noise floor, so later differences can be judged against it.

## Non-goals and anti-goals

- No new architecture, no new dataset, no changes to the shared trainer.
- Not a replacement for full d8 runs: conclusions that matter are confirmed at
  d8 on Modal.
- Anti-goal: a fast setup whose differences are below its own noise floor
  being read as real effects.

## Approaches considered

1. Mini LM (d4) on the course data — chosen. Keeps continuity with every
   chapter; small models are noisier, so the noise floor is measured first.
2. CIFAR-10 speedrun testbed — hundreds of runs per 10 minutes and good for
   optimization and generalization, but cannot test Transformer-specific
   questions and does not connect to the book's numbers. Possible later addition.
3. Synthetic tasks for small Transformers — seconds per run, but each
   phenomenon needs its own task and conclusions are task-specific.
4. cuDNN linear attention (rejected): SM100/SM103/SM107 only, so not usable on
   the SM120 5070 Ti; it also changes the model, and attention is only 13–20%
   of a step at context 1024.

## Design

- New package `experiments/fast/`.
- `fast_config(**overrides) -> TrainConfig`: model `d4` (about 6M parameters),
  `num_train_sequences=100_000` (102.4M tokens, about 17 tokens per
  parameter), batch 64 (1,563 updates), `num_evals=20`, run names prefixed
  `fast-`, tag `fast`. Everything else is the course recipe.
- No data sampling step: `num_train_sequences` already takes the first rows of
  the pre-shuffled 9.6M-sequence DCLM file on disk; validation stays the same
  1,000 sequences.
- `run_local(configs, out)`: trains configs one after another on the local GPU
  through the shared `train()`, writing each run's metrics to `out/<run>.jsonl`;
  finished runs (saved model present) are skipped. It prints and writes a CSV
  table of run name, final validation loss and seconds.
- Calibration round (`python -m experiments.fast calibrate`): learning rates
  1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2 at seed 42, then three more model
  seeds at the best one. It reports the best LR and the seed standard
  deviation σ; differences below about 2σ are treated as noise. The measured
  default LR is then written into `fast_config`.

## Left to the builder

- CLI shape beyond the `calibrate` command.
- Where outputs live (default under `results/fast/`).
