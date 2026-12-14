"""Exercise the dual-engine SIF entrypoint without CUDA, weights or a runtime."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1] / "sif"
RUNNER = HERE / "run5x5.py.in"


class Image(unittest.TestCase):
    def test_dispatch(self):
        check = runpy.run_path(str(HERE / "test_dispatch.py"))["test"]
        self.assertEqual(check(HERE / "dispatch.cpp"), 158)

    def prepare(self, *args, tokens=236, rc=0):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job.json"
            job.write_text(json.dumps({"sequences": [{"id": "example"}], "modelSeeds": [42]}))
            work = root / "new run"
            cmd = [sys.executable, "-B", RUNNER, job, work, "--tokens", str(tokens),
                   "--weights", root / "model cache", "--ccd", root / "ccd", "--prepare-only", *args]
            r = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(r.returncode, rc, r.stderr)
            if rc:
                self.assertFalse(work.exists())
                return
            receipt = json.loads((work / "command.json").read_text())
            self.assertIsNone(receipt["engine"])
            self.assertEqual(receipt["seeds"], list(range(101, 106)))
            self.assertEqual(len((work / "output/batch.txt").read_text().splitlines()), 5)
            for seed in receipt["seeds"]:
                body = json.loads((work / "input" / f"{seed}.json").read_text())
                self.assertEqual(body["modelSeeds"], [seed])
            cmd = receipt["command"]
            self.assertIn(str(HERE / "cf-cuda-od2-fast-x64-cu12.sif"), cmd)
            self.assertIn("--samples=5", cmd)
            return cmd

    def test_original_preserves_options(self):
        for model in ("mol1", "protenix2", "af3", "boltz2", "chai1", "intellifold2",
                      "rosettafold3", "opendde", "openbind0", "helico", "opendde_v2"):
            cmd = self.prepare("--original", "--model", model, "--recycles", "19",
                               "--steps", "200", "--max-msa", "1024")
            for arg in ("--original", f"--model={model}", "--recycles=19", "--steps=200",
                        "--max-msa=1024"):
                self.assertEqual(cmd.count(arg), 1)
            self.assertFalse(any(s.startswith(("--sde-base", "--adaptive")) for s in cmd))

    def test_defaults_and_token_limits(self):
        for n in (1, 2, 1024, 1025):
            cmd = self.prepare(tokens=n)
            self.assertEqual("--original" in cmd, n in (1, 1025))
            self.assertIn("--model=opendde_v2", cmd)
            self.assertFalse(any(s.startswith(("--recycles", "--steps", "--max-msa")) for s in cmd))
        self.prepare(tokens=0, rc=2)
        self.prepare("--steps", "0", rc=2)
        self.prepare("--model", "a b", rc=2)

    def test_receipt_requires_expected_engine_and_budget(self):
        check = runpy.run_path(str(RUNNER))["check_original"]
        log = ("CF25 route=original\ntrunk: 236 tokens, 1280 MSA rows\n"
               "fold 1: trunk 600 ms (20 passes), diffusion 20 ms (200 steps x 5), "
               "confidence 8 ms, total 630 ms\n")
        self.assertEqual(check(log, 236, 1, 19, 200)["nfe"], 200)
        for wrong in (log.replace("original", "optimized"), log.replace("20 passes", "10 passes"),
                      log.replace("200 steps", "144 steps"), log.replace("x 5", "x 3"),
                      log.replace("236 tokens", "235 tokens"), log + "CUDA error\n", log + log):
            with self.assertRaises(ValueError):
                check(wrong, 236, 1, 19, 200)
