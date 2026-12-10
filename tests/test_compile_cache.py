"""Persistent torch.compile artifacts across processes with empty local caches."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from compile_cache import artifact_path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Compile one small function, reusing and updating the saved artifacts, then
# report Inductor's cache hits and misses and whether the file was written.
PROGRAM = """
import json, sys
import torch
from torch._dynamo.utils import counters
from compile_cache import CompileCache

cache = CompileCache(sys.argv[1], dict(name="tiny"))

@torch.compile
def f(x, w):
    return torch.nn.functional.silu(x @ w).sum()

x = torch.randn(32, 32, device="cuda", requires_grad=True)
f(x, torch.randn(32, 32, device="cuda")).backward()
print(json.dumps(dict(
    hits=counters["inductor"]["fxgraph_cache_hit"],
    misses=counters["inductor"]["fxgraph_cache_miss"],
    saved=cache.save(),
)))
"""


class ArtifactPathTests(unittest.TestCase):
    def test_one_file_per_setup(self):
        root = Path("cache")
        a = artifact_path(root, dict(width=512, micro_batch=16))
        self.assertEqual(a, artifact_path(root, dict(micro_batch=16, width=512)))
        self.assertNotEqual(a, artifact_path(root, dict(width=512, micro_batch=32)))
        self.assertEqual(a.parent, root)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CompileCacheTests(unittest.TestCase):
    def run_fresh_process(self, root: Path, local: Path) -> dict:
        environment = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(local))
        environment.pop("TRITON_CACHE_DIR", None)
        result = subprocess.run(
            [sys.executable, "-c", PROGRAM, str(root)],
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_a_fresh_process_reuses_saved_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "persistent"
            first = self.run_fresh_process(root, Path(folder) / "local-a")
            self.assertGreater(first["misses"], 0)
            self.assertTrue(first["saved"])
            self.assertEqual(len(list(root.glob("*.bin"))), 1)

            second = self.run_fresh_process(root, Path(folder) / "local-b")
            self.assertEqual(second["misses"], 0)
            self.assertGreater(second["hits"], 0)
            # Nothing new was compiled, so the saved file is left alone.
            self.assertFalse(second["saved"])


if __name__ == "__main__":
    unittest.main()
