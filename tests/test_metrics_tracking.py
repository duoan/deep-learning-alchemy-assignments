import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from train import TrainConfig, TrainingTimeline, train


def test_trackio_storage_defaults_to_the_checkout(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo)}
    env.pop("TRACKIO_DIR", None)
    command = [
        sys.executable,
        "-c",
        (
            "import metrics.backends.trackio; "
            "from trackio.sqlite_storage import SQLiteStorage; "
            "print(SQLiteStorage.get_project_db_path('dl-alchemy'))"
        ),
    ]

    def database_path():
        return subprocess.check_output(
            command, cwd=tmp_path, env=env, text=True
        ).strip()

    assert database_path() == str(repo / "cache" / "trackio" / "dl-alchemy.db")
    env["TRACKIO_DIR"] = str(tmp_path / "custom-trackio")
    assert database_path() == str(tmp_path / "custom-trackio" / "dl-alchemy.db")


def test_module_rms_samples_only_the_training_forward():
    import torch

    from metrics.diagnostics.module_rms import (
        ModuleRMS,
        is_sampling_activations,
        pause_activation_sampling,
    )

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2)
    with ModuleRMS(model, every=2) as rms:
        rms.begin_step(0)
        with pause_activation_sampling(model):
            assert not is_sampling_activations(model)
            model(torch.tensor([[10.0]]))
        assert is_sampling_activations(model)
        model(torch.tensor([[3.0]])).sum().backward()
        assert rms.measure() == {
            "logging/rms/root/activation": 6.0,
            "logging/rms/global/activation": 6.0,
            "logging/rms/root/parameter": 2.0,
            "logging/rms/root/gradient": 3.0,
            "logging/rms/global/parameter": 2.0,
            "logging/rms/global/gradient": 3.0,
        }
        rms.begin_step(1)
        assert rms.measure() == {}
    assert not is_sampling_activations(model)


def test_tracker_selection():
    config = TrainConfig()
    assert config.resolved_metrics_backend == "trackio"
    assert replace(config, metrics_backend="none").resolved_metrics_backend == "none"
    assert replace(config, wandb_online=False).resolved_metrics_backend == "none"
    assert replace(config, wandb_online=True).resolved_metrics_backend == "wandb"
    assert (
        replace(
            config, wandb_online=False, metrics_backend="trackio"
        ).resolved_metrics_backend
        == "trackio"
    )


def test_modal_launcher_waits_only_for_trackio(monkeypatch):
    import modal_train

    remote = Mock()
    remote.spawn.side_effect = [
        SimpleNamespace(object_id=call_id)
        for call_id in ("fc-trackio", "fc-wandb", "fc-detached")
    ]
    start = Mock(with_options=Mock(return_value=remote))
    monkeypatch.setattr(modal_train, "_run_training", start)
    monkeypatch.setattr(modal_train, "app", Mock(run=lambda **kwargs: nullcontext()))
    monkeypatch.setattr(modal_train.modal, "enable_output", nullcontext)
    monkeypatch.setattr(modal_train, "_completed_model_exists", lambda _: (False, None))
    sync = Mock()
    monkeypatch.setattr(modal_train, "wait_for_modal_metrics", sync)
    jobs = modal_train.launch_training_jobs(
        [TrainConfig(module_rms_every=None), TrainConfig(metrics_backend="wandb")],
        environment_name="test-environment",
    )
    assert [job["modal_call_id"] for job in jobs] == ["fc-trackio", "fc-wandb"]
    sync.assert_called_once_with("fc-trackio", environment_name="test-environment")

    sync.reset_mock()
    modal_train.launch_training_jobs(
        [TrainConfig(module_rms_every=None)], wait_for_metrics=False
    )
    sync.assert_not_called()


def test_local_and_remote_training_metrics_merge(tmp_path, monkeypatch):
    from test_a3_trainer import TrainerTests
    from trackio.sqlite_storage import SQLiteStorage

    from metrics.runs import find_runs
    from modal_train import VOLUME_NAME, modal_metrics_output, wait_for_modal_metrics

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    monkeypatch.setattr("modal_train.MODAL_DATA_DIR", tmp_path / "volume")
    monkeypatch.setattr("modal.current_function_call_id", lambda: "fc-test")
    fixture = TrainerTests()
    fixture.setUp()
    try:
        config = replace(
            fixture.config,
            num_train_sequences=8,
            save_model=False,
            wandb_online=None,
            metrics_project="test-project",
            metrics_tags=("test",),
            run_name="local",
        )
        train(config)
        artifact = modal_metrics_output(config)
        assert artifact is not None
        assert artifact.parent == tmp_path / "volume" / "metrics" / "fc-test"
        train(replace(config, run_name="remote"), metrics_output=artifact)
        volume = Mock()
        volume.listdir.return_value = [
            SimpleNamespace(path=f"metrics/fc-test/{artifact.name}")
        ]
        data = artifact.read_bytes()
        volume.read_file.side_effect = lambda path: iter([data[:47], data[47:]])
        volume_factory = Mock(return_value=volume)
        call = Mock()
        monkeypatch.setattr("modal.Volume.from_name", volume_factory)
        monkeypatch.setattr("modal.FunctionCall.from_id", Mock(return_value=call))
        for _ in range(2):
            wait_for_modal_metrics("fc-test", environment_name="test-environment")
        volume_factory.assert_called_with(
            VOLUME_NAME, environment_name="test-environment"
        )
        volume.listdir.assert_called_with("/metrics/fc-test")
        assert call.get.call_count == 2
        runs = find_runs(backend="trackio", trackio_project="test-project", tag="test")
        assert {run.name: run.state for run in runs} == {
            "local": "finished",
            "remote": "finished",
        }
        assert len(runs[0].series("train_loss")) == 2
        with closing(
            sqlite3.connect(SQLiteStorage.get_project_db_path("test-project"))
        ) as db:
            rows = db.execute(
                "SELECT run_name, step, metrics FROM metrics ORDER BY run_name, step, id"
            ).fetchall()
        for name in ("local", "remote"):
            history = [
                (step, json.loads(values)) for run, step, values in rows if run == name
            ]
            assert [step for step, values in history if "train_loss" in values] == [
                0,
                1,
            ]
            assert [step for step, values in history if "val_loss" in values] == [1]
            assert (
                len(
                    [
                        values
                        for _, values in history
                        if "timing/total_seconds" in values
                    ]
                )
                == 1
            )
    finally:
        fixture.doCleanups()


def test_checkpoint_resume_merges_into_one_trackio_run(tmp_path, monkeypatch):
    from test_a3_trainer import TrainerTests

    from metrics.backends.trackio import import_metrics
    from metrics.runs import find_runs

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    fixture = TrainerTests()
    fixture.setUp()
    try:
        config = replace(
            fixture.config,
            num_train_sequences=16,
            wandb_online=None,
            metrics_project="resume-test",
            run_name="resumed",
            force_run=True,
        )
        prefix = tmp_path / "prefix.jsonl"
        original_begin_step = TrainingTimeline.begin_step

        def interrupt_after_two_steps(timeline: TrainingTimeline, step: int) -> None:
            original_begin_step(timeline, step)
            if step == 1:
                signal.raise_signal(signal.SIGINT)

        with monkeypatch.context() as patch:
            patch.setattr(TrainingTimeline, "begin_step", interrupt_after_two_steps)
            train(config, metrics_output=prefix)
        train(config)
        with prefix.open("rb") as stream:
            import_metrics(stream)
        runs = find_runs(
            backend="trackio", trackio_project="resume-test", name="resumed"
        )
        assert len(runs) == 1
        assert [step for step, _ in runs[0].series("train_loss")] == [0, 1, 2, 3]
    finally:
        fixture.doCleanups()


def test_launch_training_jobs_applies_group_labels(monkeypatch):
    import pytest

    import modal_train

    spawned_groups: list[str | None] = []

    def fake_spawn(config, **kwargs):
        spawned_groups.append(config.metrics_group)
        return SimpleNamespace(object_id=f"fc-{len(spawned_groups)}")

    remote = Mock()
    remote.spawn.side_effect = fake_spawn
    start = Mock(with_options=Mock(return_value=remote))
    monkeypatch.setattr(modal_train, "_run_training", start)
    monkeypatch.setattr(modal_train, "app", Mock(run=lambda **kwargs: nullcontext()))
    monkeypatch.setattr(modal_train.modal, "enable_output", nullcontext)
    monkeypatch.setattr(modal_train, "_completed_model_exists", lambda _: (False, None))

    jobs = modal_train.launch_training_jobs(
        [
            TrainConfig(run_name="a"),
            TrainConfig(run_name="b", metrics_group="explicit"),
        ],
        group="exp-a",
        wait_for_metrics=False,
    )
    assert spawned_groups == ["modal_exp-a", "modal_explicit"]
    assert [job["metrics_group"] for job in jobs] == ["modal_exp-a", "modal_explicit"]

    spawned_groups.clear()
    grouped_jobs = modal_train.launch_training_jobs(
        {
            "g1": [TrainConfig(run_name="c")],
            "g2": [
                TrainConfig(run_name="d"),
                TrainConfig(run_name="e", metrics_group="keep"),
            ],
        },
        wait_for_metrics=False,
    )
    assert spawned_groups == ["modal_g1", "modal_g2", "modal_keep"]
    assert [job["metrics_group"] for job in grouped_jobs] == [
        "modal_g1",
        "modal_g2",
        "modal_keep",
    ]

    with pytest.raises(ValueError, match="not both"):
        modal_train.launch_training_jobs(
            {"g1": [TrainConfig()]}, group="exp-a", wait_for_metrics=False
        )

    local_groups: list[str | None] = []
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(modal_train, "_should_run_local_cupti", lambda _: False)
    monkeypatch.setattr(
        "train.train",
        lambda cfg, **kwargs: local_groups.append(cfg.metrics_group),
    )

    modal_train.launch_training_jobs(
        [
            TrainConfig(run_name="local-a"),
            TrainConfig(run_name="local-b", metrics_group="explicit"),
        ],
        group="exp-a",
        local=True,
    )
    modal_train.launch_training_jobs(
        [TrainConfig(run_name="local-ungrouped")], local=True
    )
    assert local_groups == ["local_exp-a", "local_explicit", "local"]


def test_start_metric_tracker_persists_env_prefixed_group(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from typing import cast

    from trackio.sqlite_storage import SQLiteStorage

    from checkpointing import TrainingCheckpointer
    from metrics.tracker import start_metric_tracker

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    checkpointer = cast(
        TrainingCheckpointer,
        SimpleNamespace(enabled=False, write_metrics_run_state=lambda _state: None),
    )

    monkeypatch.delenv("MODAL_IS_REMOTE", raising=False)
    local_cfg = TrainConfig(
        metrics_project="group-test",
        metrics_group="1a_lr",
        run_name="local-run",
    )
    with ExitStack() as cleanup:
        tracker = start_metric_tracker(
            local_cfg,
            name="local-run",
            metadata={"metrics_group": local_cfg.resolved_metrics_group},
            output=None,
            checkpointer=checkpointer,
            cleanup=cleanup,
        )
        tracker.log({"train_loss": 1.0}, step=0, event="train")

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    modal_cfg = TrainConfig(
        metrics_project="group-test",
        metrics_group="1a_lr",
        run_name="modal-run",
    )
    with ExitStack() as cleanup:
        tracker = start_metric_tracker(
            modal_cfg,
            name="modal-run",
            metadata={"metrics_group": modal_cfg.resolved_metrics_group},
            output=None,
            checkpointer=checkpointer,
            cleanup=cleanup,
        )
        tracker.log({"train_loss": 1.0}, step=0, event="train")

    configs = SQLiteStorage.get_all_run_configs("group-test")
    assert len(configs) == 2
    groups = sorted((cfg["metrics_group"], cfg["_Group"]) for cfg in configs.values())
    assert groups == [("local_1a_lr", "local_1a_lr"), ("modal_1a_lr", "modal_1a_lr")]
