"""Host-only tests for the portable engine's public-to-native budget adapter."""
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import unittest

OD = Path(__file__).resolve().parents[1]
BUDGET = runpy.run_path(str(OD / "sif/run5x5.py.in"))["budget"]


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "policy"
        source = r"""
#include "portable/portable.cuh"
#include <iostream>
int main(int argc, char **argv) {
    if (!cf2::configure(argc, argv)) return 2;
    for (int i = 1; i < argc; ++i) std::cout << argv[i] << '\n';
    return argv[argc] != nullptr;
}
"""
        subprocess.run(["g++", "-std=c++17", "-I", OD, "-x", "c++", "-", "-o", cls.exe],
                       input=source, text=True, check=True)

    def launch(self, model, *flags, rc=0):
        r = subprocess.run([self.exe, "--model=" + model, "--seeds=11,21", *flags],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, rc, r.stderr)
        if rc:
            return
        match = re.fullmatch(r"CF27 model=(\w+) min=(\d+) max=(\d+) steps=(\d+) base=(\d+) ops=(\d+)\n", r.stderr)
        self.assertIsNotNone(match, r.stderr)
        self.assertEqual(match[1], model)
        low, high, steps, base, mask = map(int, match.groups()[1:])
        native = r.stdout.splitlines()
        self.assertIn("--seeds=11,21", native)
        self.assertEqual(native.count("--steps=" + str(steps)), 1)
        self.assertIn("--recycles=" + str(high if model == "chai1" else high - 1), native)
        self.assertFalse(any("cycle=" in arg for arg in native))
        self.assertEqual("--samples=5" in native, model == "opendde_v2")
        return (low, high, steps), base, mask

    def test_defaults_and_bounds(self):
        for model in ("opendde_v2", "mol1", "protenix2", "chai1", "alphafold3", "boltz2",
                      "intellifold2", "rosettafold3", "opendde", "openbind0", "helico"):
            for lo, hi, steps in [(None, None, None), (None, 1, 1), (2, 2, None), (2, 9, 31),
                                  (None, None, 200), (22, None, None), (1024, 1024, 144)]:
                with self.subTest(model=model, low=lo, high=hi, steps=steps):
                    flags = [f"--{k}={v}" for k, v in zip(("min-cycle", "max-cycle", "steps"),
                                                         (lo, hi, steps)) if v is not None]
                    counts, base, mask = self.launch(model, *flags)
                    self.assertEqual(counts, BUDGET(model, lo, hi, steps))
                    self.assertEqual(base, 200 if model in ("opendde_v2", "mol1") and counts[2] == 144 else 0)
                    self.assertEqual(mask, {"opendde_v2": 15, "protenix2": 15, "mol1": 31}.get(model, 0))

    def test_sampler_overrides_and_errors(self):
        self.assertEqual(self.launch("mol1", "--no-churn", "--exact"), ((20, 20, 144), 0, 0))
        self.assertEqual(self.launch("opendde_v2", "--steps", "128")[1], 200)
        for flag in ("--recycles=1", "--recycle=1", "--recycle-tolerance=0.4", "--adaptive-min=3",
                     "--min-cycle=0", "--max-cycle=1025", "--steps=65536", "--steps=1.5", "--min-cycle=4x"):
            self.launch("mol1", flag, rc=2)
        self.launch("mol1", "--min-cycle=5", "--max-cycle=3", rc=2)

    def test_prepare_both_targets(self):
        for arch in ("sm80", "sm90a"):
            subprocess.run([sys.executable, "-B", OD / "portable/build.py", "--arch", arch, "--prepare-only"],
                           check=True)


if __name__ == "__main__":
    unittest.main()
