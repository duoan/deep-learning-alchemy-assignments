from unittest.mock import Mock, call

import pytest

from train import TrainConfig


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
