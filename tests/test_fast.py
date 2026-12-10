"""The fast local d4 testbed: preset, runner and calibration (CPU only)."""

import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data import TokenDatasetConfig
from experiments.fast.calibrate import SEEDS, best_learning_rate, noise
from experiments.fast.recipe import fast_config, run_local
from model_config import LMConfig

TINY = LMConfig("tiny", 32, 8, 16, 32, 1, 2, 2, head_dim=8)


class PresetTests(unittest.TestCase):
    def test_preset_matches_the_spec(self):
        config = fast_config()
        self.assertEqual(config.model_name, "d4")
        self.assertEqual(config.num_train_sequences, 100_000)
        self.assertEqual(config.batch_size, 64)
        self.assertEqual(config.num_evals, 20)
        self.assertEqual(config.run_name, "fast-d4-lr0.004-s42")


class CalibrationTests(unittest.TestCase):
    def test_best_learning_rate_ignores_divergence(self):
        table = pd.DataFrame(
            dict(
                learning_rate=[1e-3, 4e-3, 3.2e-2],
                model_seed=[42, 42, 42],
                final_val_loss=[3.5, 3.4, float("nan")],
            )
        )
        self.assertEqual(best_learning_rate(table), 4e-3)

    def test_noise_uses_every_seed_at_the_lr(self):
        losses = [3.40, 3.41, 3.42, 3.43]
        table = pd.DataFrame(
            dict(
                learning_rate=[4e-3] * 4 + [1e-3],
                model_seed=[42, 1, 2, 3, 42],
                final_val_loss=[*losses, 3.9],
            )
        )
        self.assertAlmostEqual(noise(table, 4e-3), statistics.stdev(losses))

    def test_seed_runs_have_distinct_names(self):
        names = {fast_config(4e-3, seed).run_name for seed in (42, *SEEDS)}
        self.assertEqual(len(names), 1 + len(SEEDS))


class RunLocalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        for split in ("train", "val"):
            path = root / split
            path.mkdir()
            rng.integers(0, 32, size=(40, 8), dtype=np.uint16).tofile(
                path / "tokens.bin"
            )
            (path / "metadata.json").write_text(
                json.dumps(dict(dtype="uint16", num_sequences=40, seq_len=8))
            )
        self.out = root / "fast"
        self.config = fast_config(
            model_config=TINY,
            train_dataset=TokenDatasetConfig(
                "train", "test", 8, path=str(root / "train")
            ),
            val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
            num_train_sequences=32,
            batch_size=8,
            num_evals=2,
            precision="fp32",
            data_seed=None,
            module_rms_every=None,
            model_dir=str(root / "ckpts"),
        )

    def run_cpu(self, configs):
        with patch("torch.cuda.device_count", return_value=0):
            return run_local(configs, self.out)

    def test_run_local_tabulates_and_skips_finished_runs(self):
        first = self.run_cpu([self.config])
        self.assertEqual(list(first["run_name"]), [self.config.run_name])
        loss = first["final_val_loss"].iloc[0]
        self.assertTrue(math.isfinite(loss))
        self.assertTrue((self.out / "table.csv").is_file())
        with patch("train.train", side_effect=AssertionError("retrained")):
            second = self.run_cpu([self.config])
        self.assertEqual(second["final_val_loss"].iloc[0], loss)
        saved = pd.read_csv(self.out / "table.csv")
        self.assertAlmostEqual(saved["final_val_loss"].iloc[0], loss, places=12)

    def test_unfinished_run_is_trained_again(self):
        def stop_early(config, *, metrics_output):
            record = dict(kind="metric", step=1, metrics=dict(val_loss=3.0))
            metrics_output.parent.mkdir(parents=True, exist_ok=True)
            metrics_output.write_text(json.dumps(record) + "\n")

        with (
            patch("train.train", side_effect=stop_early),
            self.assertRaisesRegex(RuntimeError, str(self.config.run_name)),
        ):
            self.run_cpu([self.config])
        self.assertFalse((self.out / "runs" / f"{self.config.run_name}.json").exists())


if __name__ == "__main__":
    unittest.main()
