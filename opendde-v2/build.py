#!/usr/bin/env python3
"""Build the optimized OpenDDE v2 port without modifying the stock AF3 tree."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCH = {"sm80": "sm_80", "sm90a": "sm_90a"}


def run(*command, cwd=None):
    print("+", shlex.join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def prepare(target, tree):
    """Recreate the AF3 compilation unit in a private build tree."""
    src = tree / "af3/src"
    shutil.copytree(ROOT / "af3/src", src)
    # esm2.cuh includes ../af3/src/common.cuh. A symlink would find stock AF3.
    shutil.copytree(ROOT / "plm", tree / "plm")
    (tree / "cpp").symlink_to(ROOT / "cpp", target_is_directory=True)
    for layer in ("common", target):
        changes = HERE / layer
        run("patch", "--batch", "--forward", "--fuzz=0", "-p1",
            "-i", changes / "af3.patch", cwd=src)
        shutil.copytree(changes / "src", src, dirs_exist_ok=True)
    shutil.copyfile(HERE / target / "kernels/bridge.h", src / "cf15_bridge.h")


def verify(target, tree):
    """Compare the effective CUDA inputs to the archived release sources."""
    files = {f"af3/src/{f.name}": f for f in (tree / "af3/src").iterdir() if f.is_file()}
    files.update({f"kernels/{f.name}": f for f in (HERE / target / "kernels").iterdir()
                  if f.is_file()})
    files["common/plan.h"] = HERE / "common/plan.h"
    lines = (HERE / target / "sources.sha256").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in lines)}
    if set(files) != set(expected):
        raise ValueError(f"Source set changed: {sorted(set(files) ^ set(expected))}")
    for name, file in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Source differs from v8: {target}/{name}")
    print(f"{target}: verified {len(files)} release inputs")


def build(target, tree, out, cuda, jobs):
    nvcc = cuda / "bin/nvcc"
    lib = cuda / "lib64"
    # Recent nvcc can also emit generic compute_90 PTX for -arch=sm_90a.
    # The unconditional Hopper WGMMA kernels need the architecture-specific ISA.
    arch = ("-gencode=arch=compute_90a,code=sm_90a" if target == "sm90a"
            else "-arch=" + ARCH[target])
    flags = ["-std=c++17", arch, "--split-compile", str(jobs),
             "--default-stream", "per-thread", "--use_fast_math"]
    headers = ["-I", cuda / "extras/CUPTI/include"]
    kernels = HERE / target / "kernels"
    for name in ("af3", "fp8pair"):
        run(nvcc, "-O1", *flags, *headers, "-c", f"af3/src/{name}.cu",
            "-o", tree / f"{name}.o", cwd=tree)
    extra = []
    for name in (["kernels"] if target == "sm80" else ["kernels", "pipeline"]):
        selection = ["-DCF18_SELECTED=1"] if target == "sm80" else []
        obj = tree / f"{name}.o"
        run(nvcc, *selection, "-O3", *flags, "-c", kernels / f"{name}.cu", "-o", obj)
        extra.append(obj)
    if target == "sm90a":
        extra.extend(["-lcuda", "-L" + str(lib / "stubs")])
    run("g++", "-std=c++17", "-O2", "-I", cuda / "include",
        "-DCF13_ENGINE=" + ("80" if target == "sm80" else "90"),
        "-c", HERE / "engine.cpp", "-o", tree / "engine.o")
    run(nvcc, arch, tree / "af3.o", tree / "fp8pair.o", tree.parent / "standalone.o",
        tree / "engine.o", *extra, "-lcublas", "-lcublasLt", "-ldl",
        "-Xlinker", "--wrap=main", "-Xlinker", "-rpath", "-Xlinker", lib,
        "-o", tree / target)
    install(tree / target, out / target)


def install(binary, destination):
    # TMPDIR and the checkout may be on different filesystems.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / binary.name
        shutil.copy2(binary, staged)
        staged.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=[*ARCH, "both"], default="both")
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--cuda", type=Path, help="CUDA toolkit root (default CUDA_HOME or nvcc on PATH)")
    parser.add_argument("--jobs", type=int, default=4, help="nvcc split compilation threads")
    parser.add_argument("--prepare-only", action="store_true", help="Apply and verify both source layers without CUDA")
    parser.add_argument("--verify", action="store_true", help="Check the v8 input hashes before compiling")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not (ROOT / "cpp/featurise/standalone.cpp").is_file():
        parser.error("Run git submodule update --init --recursive cpp first")
    if not shutil.which("patch"):
        parser.error("Install GNU patch first")
    targets = list(ARCH) if args.arch == "both" else [args.arch]
    out = args.build_dir.resolve()
    if not args.prepare_only:
        nvcc = shutil.which("nvcc")
        cuda = args.cuda or os.getenv("CUDA_HOME") or (Path(nvcc).resolve().parents[1] if nvcc else None)
        if not cuda or not (Path(cuda) / "bin/nvcc").is_file():
            parser.error("Point --cuda or CUDA_HOME at a CUDA toolkit")
        cuda = Path(cuda).resolve()
        out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="opendde-") as tmp:
        work = Path(tmp)
        for target in targets:
            prepare(target, work / target)
            if args.verify or args.prepare_only:
                verify(target, work / target)
        if args.prepare_only:
            return
        run("g++", "-std=c++17", "-O2", "-ffp-contract=off", "-pthread", "-c",
            ROOT / "cpp/featurise/standalone.cpp", "-o", work / "standalone.o")
        for target in targets:
            build(target, work / target, out, cuda, args.jobs)
        run("g++", "-std=c++17", "-O2", "-I", cuda / "include", HERE / "dispatch.cpp",
            "-L", cuda / "lib64", "-Wl,-rpath," + str(cuda / "lib64"), "-lcudart",
            "-o", work / "opendde-v2")
        shutil.copyfile(HERE / "help.txt", out / "help.txt")
        install(work / "opendde-v2", out / "opendde-v2")
    print(f"Ready: {out / 'opendde-v2'}")


if __name__ == "__main__":
    main()
