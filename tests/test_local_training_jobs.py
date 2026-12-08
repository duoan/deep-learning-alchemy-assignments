from unittest.mock import Mock, call

import pytest

from train import TrainConfig


@pytest.mark.slow
def test_local_launcher_trains_in_order_without_modal(monkeypatch):
    import modal_train

    configs = [TrainConfig(run_name="first"), TrainConfig(run_name="second")]
    train = Mock()
    preflight = Mock()
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("train.train", train)
    monkeypatch.setattr(modal_train, "_completed_model_exists", preflight)

    modal_train.launch_training_jobs(configs, local=True)

    assert train.call_args_list == [
        call(config, raise_on_interrupt=True) for config in configs
    ]
    preflight.assert_not_called()


def test_local_launcher_requires_cuda(monkeypatch):
    import modal_train

    train = Mock()
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("train.train", train)

    with pytest.raises(RuntimeError, match="CUDA GPU"):
        modal_train.launch_training_jobs([TrainConfig()], local=True)

    train.assert_not_called()


def test_local_launcher_does_not_start_next_config_after_interrupt(monkeypatch):
    import signal
    from dataclasses import replace

    from test_a3_trainer import TrainerTests

    import modal_train
    from train import TrainingTimeline

    fixture = TrainerTests()
    fixture.setUp()
    try:
        first = replace(fixture.config, num_train_sequences=8, run_name="first")
        second = replace(first, run_name="second")
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
        original_begin_step = TrainingTimeline.begin_step

        def begin_step(timeline: TrainingTimeline, step: int) -> None:
            original_begin_step(timeline, step)
            signal.raise_signal(signal.SIGINT)

        monkeypatch.setattr(TrainingTimeline, "begin_step", begin_step)
        with pytest.raises(KeyboardInterrupt):
            modal_train.launch_training_jobs([first, second], local=True)
    finally:
        fixture.doCleanups()


def test_local_launcher_auto_cupti_for_short_run(tmp_path, monkeypatch):
    import pickle
    from pathlib import Path

    import modal_train

    captured: dict = {}

    def fake_capture(command, output, **kwargs):
        captured["command"] = command
        captured["output"] = output
        captured["kwargs"] = kwargs
        captured["config"] = pickle.loads(Path(command[-1]).read_bytes())
        return 0

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    monkeypatch.setattr("trainxray.cupti.capture", fake_capture)
    train_fn = Mock()
    monkeypatch.setattr("train.train", train_fn)

    cfg = TrainConfig(
        run_name="short-cupti",
        stop_at_step=10,
        cupti_output_dir=tmp_path / "cap",
        metrics_backend="none",
    )
    modal_train.launch_training_jobs([cfg], local=True)

    train_fn.assert_not_called()
    assert captured["output"] == tmp_path / "cap"
    assert captured["command"][1:3] == ["-m", "profiling.cupti_train"]
    assert captured["config"].run_name == "short-cupti"
    assert captured["config"].batch_size == 32
    assert captured["kwargs"]["layers"] is True
    assert captured["kwargs"]["metrics"].backend == "none"


def test_local_launcher_skips_auto_cupti_when_exceeding_max_steps(monkeypatch, capsys):
    import modal_train

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    capture_fn = Mock()
    monkeypatch.setattr("trainxray.cupti.capture", capture_fn)
    train_fn = Mock()
    monkeypatch.setattr("train.train", train_fn)

    cfg = TrainConfig(
        run_name="long-run", num_train_sequences=600_000, cupti_mode="full"
    )
    modal_train.launch_training_jobs([cfg], local=True)

    capture_fn.assert_not_called()
    train_fn.assert_called_once()
    assert "Skipping auto full CUPTI capture" in capsys.readouterr().err


def test_local_launcher_default_flight_mode_runs_for_long_run(tmp_path, monkeypatch):
    import modal_train

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    capture_fn = Mock(return_value=0)
    monkeypatch.setattr("trainxray.cupti.capture", capture_fn)
    train_fn = Mock()
    monkeypatch.setattr("train.train", train_fn)

    cfg = TrainConfig(
        run_name="long-flight",
        num_train_sequences=600_000,
        cupti_output_dir=tmp_path / "flight",
    )
    modal_train.launch_training_jobs([cfg], local=True)

    train_fn.assert_not_called()
    capture_fn.assert_called_once()
    assert capture_fn.call_args.kwargs["mode"] == "flight"


def test_local_launcher_cupti_profile_false_disables_capture(monkeypatch):
    import modal_train

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    capture_fn = Mock()
    monkeypatch.setattr("trainxray.cupti.capture", capture_fn)
    train_fn = Mock()
    monkeypatch.setattr("train.train", train_fn)

    cfg = TrainConfig(run_name="no-cupti", stop_at_step=5, cupti_profile=False)
    modal_train.launch_training_jobs([cfg], local=True)

    capture_fn.assert_not_called()
    train_fn.assert_called_once()


def test_local_launcher_cupti_profile_true_forces_long_run(
    tmp_path, monkeypatch, capsys
):
    import modal_train

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    capture_fn = Mock(return_value=0)
    monkeypatch.setattr("trainxray.cupti.capture", capture_fn)
    train_fn = Mock()
    monkeypatch.setattr("train.train", train_fn)

    cfg = TrainConfig(
        run_name="forced-cupti",
        num_train_sequences=600_000,
        cupti_profile=True,
        cupti_mode="full",
        cupti_output_dir=tmp_path / "forced",
    )
    modal_train.launch_training_jobs([cfg], local=True)

    train_fn.assert_not_called()
    capture_fn.assert_called_once()
    assert "Warning: forcing continuous full CUPTI capture" in capsys.readouterr().err


def test_checked_train_config_rejects_cupti_and_torch_profiler():
    from train import checked_train_config

    with pytest.raises(ValueError, match="cupti_profile=True"):
        checked_train_config(TrainConfig(cupti_profile=True, profile=True))

    with pytest.raises(ValueError, match="cupti_max_steps"):
        checked_train_config(TrainConfig(cupti_max_steps=0))


def test_local_launcher_stops_on_cupti_keyboard_interrupt(tmp_path, monkeypatch):
    import modal_train

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    capture_fn = Mock(return_value=130)
    monkeypatch.setattr("trainxray.cupti.capture", capture_fn)

    configs = [
        TrainConfig(run_name="first", stop_at_step=5, cupti_output_dir=tmp_path / "c"),
        TrainConfig(run_name="second", stop_at_step=5, cupti_output_dir=tmp_path / "c"),
    ]
    with pytest.raises(KeyboardInterrupt):
        modal_train.launch_training_jobs(configs, local=True)

    capture_fn.assert_called_once()
