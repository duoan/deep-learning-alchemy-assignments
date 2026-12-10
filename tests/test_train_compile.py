"""torch.compile in the shared trainer, with and without micro-batches."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data import TokenDatasetConfig
from model_config import LMConfig
from train import TrainConfig, micro_batch_compile_mode, train


class CompileModeTests(unittest.TestCase):
    def test_one_micro_batch_keeps_the_configured_mode(self):
        for mode in ("reduce-overhead", "default", "max-autotune", None):
            self.assertEqual(micro_batch_compile_mode(mode, 1), mode)

    def test_micro_batches_drop_cuda_graphs(self):
        # Replaying a CUDA graph overwrites the gradients of the previous
        # micro-batch before they are accumulated.
        self.assertEqual(micro_batch_compile_mode("reduce-overhead", 4), "default")
        self.assertEqual(
            micro_batch_compile_mode("max-autotune", 2),
            "max-autotune-no-cudagraphs",
        )
        self.assertEqual(micro_batch_compile_mode("default", 2), "default")
        self.assertEqual(micro_batch_compile_mode(None, 2), None)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CompiledMicroBatchTrainingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        for split in ("train", "val"):
            path = root / split
            path.mkdir()
            rng.integers(0, 32, size=(64, 16), dtype=np.uint16).tofile(
                path / "tokens.bin"
            )
            (path / "metadata.json").write_text(
                json.dumps(dict(dtype="uint16", num_sequences=64, seq_len=16))
            )
        self.config = TrainConfig(
            model_config=LMConfig("tiny", 32, 16, 32, 64, 2, 2, 2, head_dim=16),
            train_dataset=TokenDatasetConfig(
                "train", "test", 16, path=str(root / "train")
            ),
            val_dataset=TokenDatasetConfig("val", "test", 16, path=str(root / "val")),
            num_train_sequences=64,
            batch_size=8,
            num_micro_batches=2,
            precision="fp32",
            num_evals=1,
            data_seed=None,
            warmup_steps=2,
            wandb_online=False,
            module_rms_every=None,
            save_model=False,
            latest_checkpoint_frequency=None,
            model_dir=str(root / "models"),
        )
        self.cache = root / "compile-cache"

    def run_training(self, suffix, **options):
        output = io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            patch("train.COMPILE_CACHE_DIR", str(self.cache)),
        ):
            model = train(replace(self.config, run_name_suffix=suffix), **options)
        return model, output.getvalue()

    def test_micro_batches_compile_without_cuda_graphs_and_match_eager(self):
        compiled, log = self.run_training("compiled")
        self.assertIn("torch.compile(mode='default')", log)
        eager, eager_log = self.run_training("eager", torch_compile=False)
        self.assertNotIn("torch.compile", eager_log)
        self.assertNotIn("compile cache", eager_log)
        for name, value in eager.state_dict().items():
            torch.testing.assert_close(
                compiled.state_dict()[name], value, rtol=1e-4, atol=1e-5, msg=name
            )

    def test_a_rerun_with_another_learning_rate_loads_the_saved_compile(self):
        _, first = self.run_training("first")
        self.assertIn("Saved compile cache", first)
        self.assertEqual(len(list(self.cache.glob("*.bin"))), 1)
        self.config = replace(self.config, learning_rate=1e-3)
        _, second = self.run_training("second")
        self.assertIn("Loaded compile cache", second)
        self.assertEqual(len(list(self.cache.glob("*.bin"))), 1)

    def test_later_runs_in_one_process_reuse_the_saved_compile(self):
        # 60 sequences in batches of 8 end with a partial batch, which
        # recompiles with a dynamic batch size.
        # One micro-batch compiles with the default reduce-overhead mode.
        self.config = replace(self.config, num_train_sequences=60, num_micro_batches=1)
        _, first = self.run_training("first")
        self.assertIn("Saved compile cache", first)
        for suffix in ("second", "third"):
            _, log = self.run_training(suffix)
            self.assertIn("Loaded compile cache", log)
            self.assertNotIn("Saved compile cache", log)


if __name__ == "__main__":
    unittest.main()
