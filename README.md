# OpenDDE v2 acceleration for colabfold-cuda

[中文说明](opendde-v2/README.zh-CN.md) · [Benchmark details](opendde-v2/BENCHMARKS.md) · [Upstream README](README.upstream.md)

This branch adds a single-GPU OpenDDE v2 inference engine for **NVIDIA H100 and A100** on Linux x86-64. It brings the v8 CUDA kernels, mixed-precision profiles, adaptive stopping and memory-aware 5 × 5 runner into a native build. All changes to the engine live under [opendde-v2/](opendde-v2/). The original `./build.sh` and `./cf-af3` paths still build and run upstream code.

The starting point is [sokrypton/colabfold-cuda at b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9), the revision used for the v8 experiments. This is an independent fork.

**RTX 3090 and other models.** The [optional v9 SIF](opendde-v2/sif/) automatically uses original cf-af3 on a 3090 or when a different model is requested. On a 24 GB RTX 3090 we verified matching OpenDDE v2, Mol-1 and Protenix v2 outputs against original cf-cuda. Use `--original --model=opendde_v2` to force the original path. The [native optimized build and v8 SIF](opendde-v2/BENCHMARKS.md#hardware-checks) still require a single H100 or A100. Repacking v9 requires both prior images.

## Results against original cf-cuda

Historical v8 engine measurements with matched inputs on the same GPU model and memory capacity. Each run retained 25 candidates per input. Time includes startup, model loading, computation and output.

| GPU | Cases | Total time, original → v8 | Speedup | Mean top-1 DockQ, original → v8 | DockQ drops > 0.05 |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 100 | 12,525.73 → 4,867.31 s | **2.573×** | 0.48801 → 0.48030 | 6/100 |
| A100 80 GB | 84 | 17,288.62 → 7,490.35 s | **2.308×** | 0.49171 → 0.49281 | 5/84 |

**The headline speedups include fewer trunk passes and diffusion steps.** The original control ran 20 trunk passes and 200 diffusion steps. This branch defaults to 8–20 passes and 144 steps. Average trunk time per pass improved by 1.306× on H100 and 1.109× on A100.

**Individual results can change substantially.** On H100, top-1 DockQ for 12UB went from 0.52618 to 0.01286. Check [losses, timing definitions and evaluation limits](opendde-v2/BENCHMARKS.md) before choosing a profile. The tables describe earlier GPU runs with CUDA 12.6. Rebuilding with a different compiler or running new inputs may change speed, ranking and quality.

## Build

Use Linux x86-64 with Git, GNU patch, Python 3.9+, a CUDA-compatible C++17 host compiler and the CUDA toolkit with nvcc, cuBLAS, CUPTI headers and driver stubs. Inference also requires a compatible NVIDIA driver and libzstd. Use a checkout with LF line endings.

```bash
git clone --branch opendde-v2-optimized --recurse-submodules https://github.com/fc-jian/colabfold-cuda.git
cd colabfold-cuda
export CUDA_HOME=/usr/local/cuda
python3 opendde-v2/build.py --arch both --verify
opendde-v2/build/opendde-v2 --info
```

For one target use `--arch sm80` on A100 or `--arch sm90a` on H100. Set `--jobs 2` to limit compiler parallelism. The build applies the shared and device-specific changes in a temporary directory and places the dispatcher, help and engines together in `opendde-v2/build/`. Use the **dispatcher** for all runs. It sets kernel selection before each engine starts.

Both targets were compiled and linked with CUDA 13.2 and GCC 11 on Ubuntu 22.04 under WSL. The device code was checked with `cuobjdump`. GPU inference with these new binaries remains untested.

To check the source assembly and run the host tests without CUDA, weights or a GPU, run the following from the checkout.

```bash
python3 opendde-v2/build.py --prepare-only
python3 -m unittest discover -s opendde-v2/tests -v
```

## Prepare inputs

Prepare an AF3 JSON with inline MSAs and templates. Reuse an existing model cache and `components.cif`, or fetch them with the [upstream tools](af3/README.md). The download step requires network access, curl and gzip. Review the [OpenDDE v2 model terms](https://huggingface.co/sokrypton/af3-any-model/blob/main/opendde/LICENSE-OpenDDE-v2.md) before use.

```bash
export WEIGHTS="$HOME/.cache/localfold"
bash build.sh featurise
cpp/featurise/fetch-weights --weights-dir="$WEIGHTS" opendde_v2 ccd
export CCD="$WEIGHTS/ccd/components.cif"
```

## Run on one GPU

Expose one GPU. Keep the existing `CUDA_VISIBLE_DEVICES` in a scheduler allocation. Outside a scheduler, for example, use `export CUDA_VISIBLE_DEVICES=0`. Replace `job.json` with your input. The dispatcher selects SM80 or SM90a and forwards native input and output options.

```bash
BIN=opendde-v2/build/opendde-v2
"$BIN" --show-target
"$BIN" --job=job.json --out=fold.cif --weights-dir="$WEIGHTS" --ccd="$CCD"
```

The model is `opendde_v2`. The default is five samples per seed, using the job's model seeds or seed 42. Explicit `--seed`, `--seeds` and `--samples` are honored. Use `--help` for [all options](opendde-v2/help.txt).

| Flags | Trunk passes | Diffusion steps |
|---|---:|---:|
| Omit both | 8–20, adaptive per seed | 144 |
| `--recycles=N` only | N + 1 | 144 |
| `--steps=M` only | 10 | M |
| `--recycles=19 --steps=200` | 20 | 200 |

The last row matches the control's work budget while retaining mixed precision and optimized kernels. For the original control use the unmodified [upstream AF3 path](af3/README.md) with `--model=opendde_v2` and the same seeds, samples, MSA cap and inputs.

### Memory-aware 5 × 5 inference

For the benchmark protocol, supply the actual unexpanded token count. The example assumes 600 tokens. Use a new work directory on every run.

```bash
python3 opendde-v2/run5x5.py job.json results-600 \
  --tokens 600 --weights "$WEIGHTS" --ccd "$CCD"
```

The runner creates independent inputs for seeds 101–105 with five candidates each. It checks the engine logs and all 25 candidate files, then writes the winning path, timings and policy to `results-600/result.json`. Add `--prepare-only` with a different work directory to inspect inputs and commands offline. The dry run skips the GPU query, so live VRAM can still change process grouping.

The runner accepts 2–1,024 tokens. Historical 5 × 5 complex validation reached 911 tokens. Prefer 80 GB for large inputs. The planner can reduce peak memory, but an input can still exceed VRAM. See [memory rules](opendde-v2/BENCHMARKS.md#memory-policy).

## What changed

| Area | Implementation |
|---|---|
| Trunk and sampler | Stop after two consecutive global and cross-chain distance RMS changes below 0.35 Å, with a floor of 8 and a cap of 20 passes. Keep the first 121 stochastic updates on the 200-step grid and reduce the tail to 23 updates. |
| [H100](opendde-v2/sm90a/) | FP8 projections in 36 blocks, including outgoing projections. TMA and WGMMA kernels, shared-bias Triangle Attention, double buffering and fused residual writes. |
| [A100](opendde-v2/sm80/) | INT8 weights and activations in 47 blocks, including outgoing projections. Selective 48-key attention tiles, the existing 64-key path and buffered output projections. |
| [Memory and batching](opendde-v2/run5x5.py) | Select workspace and sample batches from input shape and available memory. Release graph allocations between seeds for long or memory-constrained runs. |

## Source and model terms

The upstream [license](LICENSE) and [original documentation](README.upstream.md) are preserved. The [cpp submodule](https://github.com/sokrypton/colabfold-cpp/tree/f7a6a02f043b9c9359488ee9d84ba2dfc53c2b23) supplies the native featurizer. This branch excludes model weights, CCD, benchmark inputs and prebuilt SIF images. The model has its own [Community License](https://huggingface.co/sokrypton/af3-any-model/blob/main/opendde/LICENSE-OpenDDE-v2.md).
