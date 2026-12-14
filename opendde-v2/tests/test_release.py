"""CPU-only checks for the production launcher, batching and source assembly."""

import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

TESTS = Path(__file__).resolve().parent
HERE = TESTS.parent
sys.path.insert(0, str(HERE))
import run5x5 as runner


class Launcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        out = Path(tmp.name)
        cls.command = out / "opendde-v2"
        shutil.copyfile(HERE / "help.txt", out / "help.txt")
        subprocess.run(["g++", "-std=c++17", "-I", TESTS, HERE / "dispatch.cpp",
                        "-o", cls.command], check=True)
        for cc, target in [(80, "sm80"), (90, "sm90a")]:
            subprocess.run(["g++", "-std=c++17", f"-DCF13_ENGINE={cc}",
                            HERE / "engine.cpp", TESTS / "echo_main.cpp",
                            "-Wl,--wrap=main", "-o", out / target], check=True)

    def invoke(self, *args, cc=90, devices=1, status=0):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CF")}
        env.update(TEST_CC=str(cc), TEST_DEVICES=str(devices), CF5_SAMPLE_BATCH="2")
        result = subprocess.run([self.command, *args], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout.splitlines()

    def test_before_main_and_masks(self):
        for cc, selector, mask in [(90, "auto/9200001/", "00"*8 + "3f"*36 + "00"*8),
                                   (80, "//auto", "00"*2 + "3f"*42 + "00" + "3f"*5 + "00"*2)]:
            args = self.invoke("--job=test.json", "--seeds=11,42", cc=cc)
            self.assertIn("early=" + selector, args)
            self.assertIn("mask=" + mask, args)
            self.assertIn("samples=auto", args)
            self.assertIn("--seeds=11,42", args)
            self.assertIn("--samples=5", args)
            self.assertIn("--model=opendde_v2", args)
            self.assertIn("--adaptive-recycle", args)
            self.assertIn("--steps=144", args)
            self.assertIn("--recycles=19", args)
            self.assertIn("--sde-base=200", args)
            self.assertIn("--tri-fast", args)

    def test_budget_overrides(self):
        for flags,lo,hi,steps in [
            (["--steps=128"],8,20,128),
            (["--steps=144"],8,20,144),
            (["--min-cycle=6","--max-cycle=6"],6,6,144),
            (["--min-cycle=1","--max-cycle=1"],1,1,144),
            (["--steps=200","--min-cycle","20","--max-cycle","20"],20,20,200),
            (["--min-cycle=4","--max-cycle=7","--steps=200"],4,7,200)]:
            args = self.invoke("--batch=list.txt", "--samples=3", *flags)
            self.assertIn(f"--recycles={hi-1}", args)
            self.assertIn(f"--steps={steps}", args)
            self.assertIn("--samples=3", args)
            self.assertEqual("--adaptive-recycle" in args,lo<hi)
            if lo<hi:
                self.assertIn(f"--adaptive-min={lo}",args)
                self.assertIn(f"--adaptive-max={hi}",args)
            self.assertEqual("--sde-base=200" in args, steps in (128,144))

    def test_invalid_options(self):
        for flag in ("--steps=0", "--recycles=-1", "--samples=0", "--exact",
                     "--model=af3", "--gpus=2", "--out=invalid", "--tri-fast"):
            self.invoke("--batch=list", flag, status=2)

    def test_device_selection(self):
        for cc, n in [(86, 1), (89, 1), (90, 0), (80, 2)]:
            self.invoke("--show-target", cc=cc, devices=n, status=2)
        data = json.loads(self.invoke("--show-target", cc=80)[0])
        self.assertEqual((data["arch"], data["free_bytes"]), ("sm80", 37_000_000_000))
        self.assertTrue(self.invoke("--help", devices=0))
        self.assertIn("--server=jobs", self.invoke("--job=a", "--server=jobs", devices=0))


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "a user's work"
        self.job = Path(tmp.name) / "input.json"
        self.job.write_text(json.dumps({"sequences": [{"id": "placeholder"}], "modelSeeds": [42]}))

    def test_prepare_only(self):
        command = [sys.executable, HERE / "run5x5.py", self.job, self.work, "--prepare-only",
                   "--tokens=911", "--weights=cache", "--ccd=components.cif"]
        subprocess.run(command, check=True, capture_output=True)
        info = json.loads((self.work / "command.json").read_text())
        self.assertTrue(info["adaptive"])
        self.assertEqual(info["seeds"], list(range(101, 106)))
        cmds = runner.split_commands(self.work, info["command"])
        self.assertEqual(len(cmds), 5)
        for s, cmd in zip(runner.SEEDS, cmds):
            batch = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--batch=")))
            out, job = shlex.split(batch.read_text())
            self.assertEqual(Path(out).parent.name, f"seed_{s}")
            data = json.loads(Path(job.split("=", 1)[1]).read_text())
            self.assertEqual(data["modelSeeds"], [s])
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_vram_boundaries(self):
        for arch, length, free, expected in [
                ("sm80", 699, 39, False), ("sm80", 700, 39, True),
                ("sm80", 800, 43, True), ("sm80", 800, 44, False),
                ("sm80", 911, 70, False), ("sm80", 912, 70, True),
                ("sm90a", 799, 39, False), ("sm90a", 800, 39, True),
                ("sm90a", 911, 40, False)]:
            self.assertEqual(runner.isolate_seeds(length, arch, free), expected)

    def test_ranking_and_incomplete_output(self):
        runner.make_inputs(self.job, self.work)
        for seed in runner.SEEDS:
            folder = self.work / "output" / f"seed_{seed}"
            with (folder / "fold_ranking_scores.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["seed", "sample", "ranking_score"])
                for sample in range(5):
                    writer.writerow([seed, sample, 0.91 if sample in (1, 2) else 0.7])
                    (folder / f"fold_sample{sample}.cif").write_text("test")
        picked = runner.best(self.work)
        self.assertEqual((picked["seed"], picked["sample"]), (101, 1))
        (folder / "fold_sample4.cif").write_text("")
        with self.assertRaises(ValueError):
            runner.best(self.work)

    def test_sources(self):
        subprocess.run([sys.executable, HERE / "build.py", "--prepare-only"], check=True)


if __name__ == "__main__":
    unittest.main()
