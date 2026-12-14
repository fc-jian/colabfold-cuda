# OpenDDE v2 acceleration for colabfold-cuda

[中文说明](opendde-v2/README.zh-CN.md) · [Benchmark details](opendde-v2/BENCHMARKS.md) · [Upstream README](README.upstream.md)

This branch adds a single-GPU OpenDDE v2 inference engine for **NVIDIA H100 and A100** on Linux x86-64. It brings the v8 CUDA kernels, mixed-precision profiles, adaptive stopping and memory-aware 5 × 5 runner into a native build. All changes to the engine live under [opendde-v2/](opendde-v2/). The original `./build.sh` and `./cf-af3` paths still build and run upstream code.

The starting point is [sokrypton/colabfold-cuda at b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9), the revision used for the v8 experiments. This is an independent fork.

**RTX 3090 and other models.** The default SIF [`cf-cuda-od2-fast-x64-cu12`](opendde-v2/sif/) automatically uses original cf-af3 on a 3090 or when a different model is requested. Across RTX 3090, A100 and H100, [18 paired checks](opendde-v2/sif/README.md#paired-image-results) matched all 1,440 files against the selected source image for OpenDDE v2, Mol-1 and Protenix v2. Use `--original --model=opendde_v2` to force the original path. The [native optimized build and v8 SIF](opendde-v2/BENCHMARKS.md#hardware-checks) still require a single H100 or A100. Repacking the image requires both prior images.

## Results against original cf-cuda

**At 20 trunk passes and 200 diffusion steps, v8 achieved a 1.269× speedup on H100 and 1.093× on A100.** With both a shorter diffusion schedule and adaptive recycling, the overall speedups were 2.573× and 2.323×. Each GPU has 80 GB. Its control is original cf-cuda on the same model and capacity.

Both GPUs used the same 100 inputs (236–911 tokens), with five samples for each seed from 101 through 105. For each configuration we selected the candidate with the highest full-precision `ranking_score` among the 25 predictions, then evaluated it with DockQ 2.1.3. Ratios use total wall time. For each GPU the successive changes capture implementation and precision, fewer diffusion steps, then fewer trunk passes.

| GPU | Configuration | Passes / steps | Seconds per input | vs previous | vs original | Mean top-1 DockQ |
|---|---|---:|---:|---:|---:|---:|
| H100 | Original cf-cuda | 20 / 200 | 125.26 | — | 1.000× | 0.48801 |
| H100 | v8, same counts | 20 / 200 | 98.71 | 1.269× | **1.269×** | 0.49082 |
| H100 | Shorter diffusion | 20 / 144 | 96.46 | 1.023× | 1.299× | 0.49115 |
| H100 | Adaptive recycling | 8–20 / 144 | 48.67 | 1.982× | **2.573×** | 0.48030 |
| A100 | Original cf-cuda | 20 / 200 | 233.97 | — | 1.000× | 0.48399 |
| A100 | v8, same counts | 20 / 200 | 214.07 | 1.093× | **1.093×** | 0.48742 |
| A100 | Shorter diffusion | 20 / 144 | 209.39 | 1.022× | 1.117× | 0.48684 |
| A100 | Adaptive recycling | 8–20 / 144 | 100.70 | 2.079× | **2.323×** | 0.48245 |

Both fixed-budget runs were paired on the same device. The original and default rows reuse 100 historical H100 pairs and 84 historical A100 pairs, with 16 new A100 pairs. Batch conditions can affect these ratios. The expanded panel includes screening and related cases. See the [separate 84-case holdout and paired checks](opendde-v2/BENCHMARKS.md).

**Top-1 DockQ fell by more than 0.05 for 6 H100 inputs and 6 A100 inputs.** On both GPUs 12UB lost accuracy even at the original work budget. The large drops on 9WC7 (H100) and 9XTH (A100) appeared with adaptive stopping. See [individual losses and scores by stage](opendde-v2/BENCHMARKS.md#individual-losses).

![Inference time versus token count for original cf-cuda and v8 defaults](opendde-v2/benchmarks/figures/runtime.png)

![Fraction of top-ranked structures above each DockQ threshold](opendde-v2/benchmarks/figures/dockq.png)

### Fresh build versus the v8 release SIF

We cloned [819ee6c8](https://github.com/fc-jian/colabfold-cuda/commit/819ee6c8acbe07f9958f3f0cfc2e4ee5638c6ecf) recursively and followed the single-target instructions below on each GPU with CUDA 12.6.77. We reran eight inputs per GPU, pairing source and SIF defaults on the same physical device. A ratio above one favors the native build. Each input contributes 25 structures, 25 confidence summaries, 25 full confidence files and 5 ranking CSVs.

| GPU | v8 SIF → source, seconds | SIF / source | Identical files | Same top pick | Max absolute ΔDockQ |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 541.11 → 535.95 | 1.010× | 640/640 | 8/8 | 0 |
| A100 80 GB | 1,115.96 → 1,112.70 | 1.003× | 640/640 | 8/8 | 0 |

[Budget chart](opendde-v2/benchmarks/figures/budget.png) · [Per-input results](opendde-v2/benchmarks/cases.csv) · [All four budgets](opendde-v2/benchmarks/budgets.csv) · [Fresh paired runs](opendde-v2/benchmarks/paired.csv)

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

Both targets were compiled and linked with CUDA 13.2 and GCC 11 on Ubuntu 22.04 under WSL. The device code was checked with `cuobjdump`. The inference checks above used the CUDA 12.6.77 Linux builds.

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
