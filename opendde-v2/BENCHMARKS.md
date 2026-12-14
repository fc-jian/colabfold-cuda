# OpenDDE v2 benchmark notes

[Build and run](../README.md) · [中文说明](README.zh-CN.md)

## Choosing the matching results

| Question | Evidence | Scope |
|---|---|---|
| How did the standard 10.0 image compare with original cf-cuda? | [22 same-card pairs](sif/reference-v10/paired.csv) · [68 runs](sif/validation-v10.csv) · [Protocol and losses](sif/validation-v10.md) | Three models, four GPU models. OpenDDE v2 had four cases per RTX card and one each on H100 and A100. |
| What changes if stopping is stricter? | [Paired thresholds](benchmarks/early-stopping/README.md) | A separate experimental build, eight inputs across twelve device and input combinations. The paired fixed 20/144 run isolates stopping. |
| Where do the H100 and A100 100-case results come from? | [Matched 80 GB results](#matched-80-gb-results) | Historical v8 deployment measurements, with original cf-cuda as the reference on each GPU model. |

The 10.0 tables list pass counts for seeds 101–105 in order. The v8 tables below sum those counts. Use the [10.0 image guide](sif/README.md#migrating-from-90) for current CLI syntax.

The 100-case panels compare original cf-cuda with the engines packaged in the v8 release. The [rebuild check](#five-way-checks-on-the-same-physical-gpu) also compares the actual release SIF and the GitHub source build directly. All use CUDA 12.6.77. Run `python3 opendde-v2/benchmarks/verify.py` from the repository root to [check the public tables](benchmarks/verify.py) with the Python standard library. The check recomputes the ratios and summary statistics from the CSV files. It requires no models, structures or GPU.

## Protocol

The commands and cohort definitions below describe the historical v8 comparison. The legacy recycle flag belongs to the unmodified upstream executable. The 10.0 launcher expresses this control as `--min-cycle 20 --max-cycle 20 --steps 200` with an explicit model and `--original`.

- The baseline is original cf-cuda at [b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9), with OpenDDE v2, `--recycles=19 --steps=200`, the same GPU model and capacity, and the same prepared inputs, MSAs, templates and weights. Both paths used a 1,280 MSA cap and seeds 101–105 with five samples each.
- Take the highest native ranking score across all 25 candidates from the full-precision CSV. Resolve ties by ascending seed, then sample index. Evaluate just that candidate against the reference using DockQ 2.1.3 with a fixed chain mapping and the antibody and antigen chains grouped into their respective sides. References are used only for evaluation.
- Wall time runs from launch of the native process or container through process exit. It includes model loading and output writes. Queue time, scoring and verification are separate. Overall speedup is the sum of original times divided by the sum of optimized times on matched inputs. CSV pass counts sum the five seeds. Step counts are per diffusion trajectory. Each pass count in a configuration label is per seed.
- H100 and A100 use the same 100 inputs, 236–911 tokens. The H100 original and default rows are retained measurements. The batches had different CPU allocations (one core and two cores) and only four pairs shared a physical card. A100 combines 84 retained pairs with 16 additional pairs. Its original and default runs used the same physical device per case. The expanded A100 panel is a coverage check that includes screening and related cases.
- We measured two additional v8 configurations for every input, holding the trunk at 20 passes. Each pair ran on one GPU with the order alternated between 200 and 144 steps. Timing differences between earlier and new batches can affect comparisons with the original and default profiles. Optimized kernels and precision remain enabled in both intermediate configurations.
- Intervals for the full panels use 10,000 paired case bootstrap samples, seed 2401, and the 2.5th and 97.5th percentiles. They describe variability across these cases. They cannot rule out training overlap or account for all relatedness. The original holdout analysis used group resampling.

## Matched 80 GB results

| Metric | H100 | A100 |
|---|---:|---:|
| Wall time in seconds, original → default | 12,525.73 → 4,867.31 | 23,396.67 → 10,069.62 |
| Speedup and paired 95% interval | 2.573× [2.531, 2.610] | 2.323× [2.293, 2.348] |
| Trunk passes across 500 seeds | 10,000 → 4,225 | 10,000 → 4,213 |
| Mean time per trunk pass (ms) | 1,066.7 → 817.0 | 2,050.2 → 1,852.6 |
| Largest sampled usage (MiB) | 37,608 → 28,970 | 38,285 → 28,601 |
| Mean top-1 DockQ | 0.48801 → 0.48030 | 0.48399 → 0.48245 |
| Median top-1 DockQ | 0.62340 → 0.65029 | 0.61475 → 0.64027 |
| Mean ΔDockQ and paired 95% interval | -0.00771 [-0.03003, 0.01265] | -0.00154 [-0.02097, 0.01815] |
| Mean absolute ΔDockQ | 0.03595 | 0.03681 |
| Losses / gains larger than 0.05 | 6 / 6 | 6 / 8 |
| Inputs with a different top seed or sample | 72 | 85 |
| DockQ > 0.23 | 63 → 62 | 63 → 62 |
| DockQ > 0.49 | 59 → 57 | 58 → 59 |
| DockQ > 0.80 | 30 → 30 | 30 → 31 |

Per-pass time averages each input’s trunk time divided by its actual pass count. It includes graph capture and setup. Whole-device memory samples were recorded at 500 ms for the original H100 run and 200 ms for other runs. Brief peaks can be missed.

### Frozen A100 holdout

The original 84-case A100 comparison excluded nine screening cases and seven related cases. It took 17,288.62 → 7,490.35 seconds (2.308×, 95% interval [2.268, 2.338] from 50,000 draws across 62 groups). Mean top-1 DockQ changed from 0.49171 to 0.49281 with five losses over 0.05. H100 on these inputs took 9,288.57 → 3,623.17 seconds (2.564×) with mean DockQ 0.48324 → 0.48981 and four losses over 0.05.

The 84-case A100 ablation that restored outgoing projections to floating point took 2.08% longer. Of the 62 groups, 31 improved and 31 declined. Mean absolute deviation decreased, while mean top-1 DockQ fell to 0.48243. The shipped profile keeps those projections quantized and has no target-specific exceptions.

### Sequence length

| GPU | Tokens | Cases | Speedup | Mean top-1 DockQ, original → v8 | Drops > 0.05 |
|---|---|---:|---:|---:|---:|
| H100 | ≤384 | 29 | 2.315× | 0.51958 → 0.52917 | 1 |
| H100 | 385–699 | 58 | 2.588× | 0.50712 → 0.50233 | 4 |
| H100 | ≥700 | 13 | 2.660× | 0.33231 → 0.27298 | 1 |
| A100 | ≤384 | 29 | 2.104× | 0.51948 → 0.52171 | 2 |
| A100 | 385–699 | 58 | 2.336× | 0.51596 → 0.51194 | 4 |
| A100 | ≥700 | 13 | 2.391× | 0.26218 → 0.26328 | 0 |

### Individual losses

All declines in top-ranked DockQ larger than 0.05 between original cf-cuda and the default profile are listed below. The [full table](benchmarks/cases.csv) also contains gains and each input’s ranking choices.

- **H100** 9WC7 -0.70712, 12UB -0.51332, 9Y0E -0.16676, 9N5I -0.09156, 9Q24 -0.07502, 9NPG -0.06145.
- **A100** 9XTH -0.55453, 12UB -0.32499, 9RH2 -0.15069, 9Y0E -0.13780, 9Q69 -0.07001, 9NPG -0.06227.

### When did the losses appear?

These selected examples show the top-ranked DockQ at each stage. A change can reflect a different ranking winner, a different structure, or both. The same-count stage changes several kernels and precision choices together. It cannot identify the effect of a single projection.

| GPU | Input | Original | Same counts | 20 passes, 144 steps | Adaptive, 144 steps | Adaptive passes per seed, mean |
|---|---|---:|---:|---:|---:|---:|
| H100 | 12UB | 0.52618 | 0.00640 | 0.00640 | 0.01286 | 11.0 |
| A100 | 12UB | 0.35467 | 0.02779 | 0.02779 | 0.02968 | 8.8 |
| H100 | 9WC7 | 0.71905 | 0.69197 | 0.69200 | 0.01193 | 8.0 |
| A100 | 9XTH | 0.63438 | 0.85982 | 0.85973 | 0.07985 | 8.0 |

## Measured effect of the budget changes

![Time for each of the four budgets](benchmarks/figures/budget.png)

At each stage, time saved is the preceding row’s total wall time minus the current total. The incremental ratios multiply to the overall speedup. Implementing the changes in a different order could change each contribution. The first comparison includes kernel, precision and dispatch changes together.

| GPU | Change | Seconds saved | Share of total | Incremental ratio and 95% interval | Mean ΔDockQ vs previous | Losses > 0.05 vs previous |
|---|---|---:|---:|---:|---:|---:|
| H100 | Same counts, v8 implementation | 2,654.89 | 34.67% | 1.269× [1.264, 1.274] | +0.00281 | 5 |
| H100 | 200 → 144 diffusion steps | 224.90 | 2.94% | 1.023× [1.021, 1.026] | +0.00033 | 1 |
| H100 | 20 → 8–20 trunk passes | 4,778.63 | 62.40% | 1.982× [1.948, 2.010] | -0.01086 | 8 |
| A100 | Same counts, v8 implementation | 1,989.48 | 14.93% | 1.093× [1.090, 1.096] | +0.00343 | 4 |
| A100 | 200 → 144 diffusion steps | 468.59 | 3.52% | 1.022× [1.021, 1.024] | -0.00057 | 1 |
| A100 | 20 → 8–20 trunk passes | 10,868.98 | 81.56% | 2.079× [2.050, 2.103] | -0.00439 | 8 |

[All four budgets per input](benchmarks/budgets.csv) · [Summary, intervals and losses for each stage](benchmarks/summary.json)

### Five-way checks on the same physical GPU

Each of eight inputs per GPU ran all four configurations and a fresh native build at default settings. We alternated the order by input. This subset covers 236–911 tokens and deliberately includes sensitive examples. Use it for deployment checks. Its case mix differs from the full panel.

| GPU | v8 SIF → source, seconds | SIF / source | Identical files | Same top pick | Max absolute ΔDockQ |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 541.11 → 535.95 | 1.010× | 640/640 | 8/8 | 0 |
| A100 80 GB | 1,115.96 → 1,112.70 | 1.003× | 640/640 | 8/8 | 0 |

| GPU | Same pass counts | Same top CIF | Same CIFs | Same summaries | Same full confidence files | Same rankings |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 8/8 | 8/8 | 200/200 | 200/200 | 200/200 | 40/40 |
| A100 | 8/8 | 8/8 | 200/200 | 200/200 | 200/200 | 40/40 |

[Individual five-way measurements](benchmarks/paired.csv) include changes in DockQ and timing for each input. The ratios compare summed times. They include the difference between native and container startup. Compiler versions, drivers, runtime libraries and other inputs can change these results.

As a check on the different measurement batches, the table below repeats the speed breakdown using only the eight fresh, same-device comparisons. The last column is the range across individual inputs, including startup.

| GPU | Implementation | Fewer steps | Fewer passes | Overall vs original | SIF / source range |
|---|---:|---:|---:|---:|---:|
| H100 | 1.269× | 1.020× | 1.976× | 2.559× | 0.983–1.130× |
| A100 | 1.092× | 1.019× | 2.106× | 2.344× | 0.987–1.022× |

## Implementation

- **Common path.** The stopping rule starts measuring distances at pass 6. Both global and cross-chain RMS changes must stay below 0.35 Å twice consecutively before stopping at pass 8 or later. The default sampler keeps the first 121 stochastic updates and the endpoint on the original 200-step grid. The final 79 updates become 23. Fused projection kernels combine gate, layout conversion and residual operations to reduce memory traffic.
- **H100.** The profile protects the four MSA blocks and both ends of the Pairformer. It uses FP8 E4M3 in P4–P39 (zero-based) with FP32 accumulation. Long Triangle Attention uses asynchronous TMA loads, double buffering and shared bias. In a separate ten-length microbenchmark the selected row and column attention stripes ran 1.229× faster than their reference kernels. This is a kernel-only measurement.
- **A100.** The profile protects global blocks 0, 1, 44, 50 and 51. The remaining 47 use INT8 activations and weights with INT32 accumulation for incoming and outgoing triangle input projections and the transition up projection. Attention, triangle contraction and down projection retain floating point. The engine selects padded 48-key tiles where beneficial and keeps the native 64-key path.

## Memory policy

Each seed uses the unexpanded token count `N`, expanded structure length `S`, and free and total device memory. The workspace estimate is `6,000,000,000 + 16,000 N² + 6,500 S²` bytes, with reserve `max(2 GB, VRAM / 12)`. The policy switches to the long-input path at `N ≥ 700` or `S ≥ 1,350` and to a tighter path when the estimate plus reserve exceeds free memory. Diffusion can split the five samples into smaller batches.

The [runner](run5x5.py) also starts a separate process for each seed under the following conditions to release graph allocations. Free memory uses decimal GB.

| Device | Conditions for seed isolation |
|---|---|
| A100 | N > 911, or N ≥ 800 with <44 GB free, or N ≥ 700 with <40 GB free |
| H100 | N ≥ 800 with <40 GB free |

An earlier six-case SM80 test on A100 40 GB took 1,937.75 → 841.20 s (2.304×) with mean top-1 DockQ 0.35675 → 0.29644. One case lost more than 0.05. This small test predates the final v8 build. A 911-token case on 40 GB used 39,475 MiB with a shared process and 27,055 MiB with seed isolation. Peak memory depends on the input, driver and other allocations. The runner's 1,024-token limit exceeds the longest validated 5 × 5 complex (911).

## Reproduction boundaries

The v8 image was separately checked on two inputs per architecture (9XTH and 9Z9F). Candidate structures, confidence files and rankings matched the packaged engines' earlier outputs. Those checks cover the historical default batch mode. The [source manifests](sm90a/sources.sha256) for [both targets](sm80/sources.sha256) cover the assembled AF3 sources, the selected CUDA kernels and the profile header. They allow `build.py --prepare-only` to catch source drift before compilation. They cannot prove bitwise equivalence of a different toolchain or validate a new GPU run.

## Hardware checks

A fresh recursive clone of [819ee6c8](https://github.com/fc-jian/colabfold-cuda/commit/819ee6c8acbe07f9958f3f0cfc2e4ee5638c6ecf) passed the 8 host tests and the source checks for both targets. With CUDA 12.6, the SHA-256 hashes of all named CUDA machine-code sections matched those of the corresponding engines in v8 (755/755 on SM80 and 882/882 on SM90a). The enclosing fatbinary hashes differ. This static test compares compiled device instructions only.

**RTX 3090 24 GB.** On a GeForce RTX 3090 with driver 560.35.05, CUDA runtime 12.6 and 24,155 MiB free, we tested the unmodified v8 SIF on 9HO4 (236 tokens, five seeds and five samples). The image SHA-256 was `0e79f5ba648f09d84f139c1f2e3c4547c5adc8c6ecca3dcbea05566dd18977e0`.

| Check | Observation |
|---|---|
| Help, build information and device discovery | Succeeded. The image reported compute capability 8.6 and target `sm80`. |
| Public image batch and release runner | Both exited with code 2 before inference. The [native dispatcher](dispatch.cpp) also requires 8.0 or 9.0. |
| Embedded SM80 engine, diagnostic only | Loaded the input, then exited with code 2 at the [INT8 hardware check](sm80/src/cf7_ampere.cuh#L14-L19). The engine requires `ccOf() == 80`. Peak sampled usage was 6,277 MiB. |

The failure was a hardware compatibility check. No out-of-memory error occurred and no candidates were produced. This result applies to v8. The v9 image selected the original SM80 binary on the same card. [Version 10 results](sif/README.md#validation) cover the portable native-precision engine with the adaptive budget.
