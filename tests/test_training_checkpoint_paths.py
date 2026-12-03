import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import train
import utils


def test_checkpoint_roots_use_the_checkout_locally_and_the_modal_volume_remotely(
    monkeypatch,
):
    for name in ("CONFIG_MODEL_DIR", "CONFIG_SCRATCH_ROOT"):
        monkeypatch.setattr(utils, name, None)
    for name in (
        "DL_ALCHEMY_MODEL_DIR",
        "DL_ALCHEMY_SCRATCH_ROOT",
        "DL_ALCHEMY_MODAL_MODEL_DIR",
        "DL_ALCHEMY_MODAL_DATA_DIR",
    ):
        monkeypatch.delenv(name, raising=False)

    assert Path(utils.default_local_user_config("test").model_dir) == (
        utils.REPO_ROOT / "ckpts"
    )
    assert utils.modal_user_config().model_dir == "/root/data/ckpts"


def test_config_hash_distinguishes_runs_with_the_same_name():
    config = train.TrainConfig(run_name="same-name")
    checkpoint = train.training_checkpoint_name(config)

    assert re.fullmatch(r"same-name-[0-9a-f]{16}", checkpoint)
    assert checkpoint != train.training_checkpoint_name(replace(config, num_evals=1))
    assert checkpoint != train.training_checkpoint_name(replace(config, stop_at_step=3))


def test_checkpoint_hash_is_stable_across_dictionary_order_and_output_root():
    config = train.TrainConfig(
        run_name="same-name",
        model_builder_kwargs={"a": 1, "b": 2},
        init_checkpoint_path=Path("initial"),
    )
    relocated = replace(
        config,
        model_builder_kwargs={"b": 2, "a": 1},
        model_dir="/root/data/ckpts",
        init_checkpoint_path="initial",
        force_run=True,
        metrics_group="1a_lr",
    )
    assert train.training_checkpoint_name(config) == train.training_checkpoint_name(
        relocated
    )


def test_modal_completed_model_check_uses_the_remote_checkpoint_name(monkeypatch):
    import modal_train
    from model_io import CONFIG_FILENAME, WEIGHTS_FILENAME

    volume = Mock()
    volume.listdir.return_value = [
        SimpleNamespace(path=filename)
        for filename in (CONFIG_FILENAME, WEIGHTS_FILENAME)
    ]
    monkeypatch.setattr(modal_train, "user_volume", volume)
    config = train.TrainConfig(run_name="same-name")
    exists, _ = modal_train._completed_model_exists(config)
    assert exists
    remote = replace(config, model_dir=str(modal_train.MODAL_MODEL_DIR))
    volume.listdir.assert_called_once_with(
        f"/ckpts/{train.training_checkpoint_name(remote)}"
    )
