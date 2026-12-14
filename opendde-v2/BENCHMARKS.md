# OpenDDE v2 benchmark notes

[Build and run](../README.md) · [中文说明](README.zh-CN.md)

These are historical measurements of the engines used for the v8 container, compiled with CUDA 12.6.77. The portable source build in this branch has a new native dispatcher. Its compile and host checks are separate from the GPU measurements below.

## Protocol

- The baseline is original cf-cuda at [b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9), with OpenDDE v2, `--recycles=19 --steps=200`, the same GPU model and capacity, and the same prepared inputs, MSAs, templates and weights. Both paths used a 1,280 MSA cap and seeds 101–105 with five samples each.
- Take the highest native ranking score across all 25 candidates from the full-precision CSV. Resolve ties by ascending seed, then sample index. Evaluate just that candidate against the reference using DockQ 2.1.3 with a fixed chain mapping and the antibody and antigen chains grouped into their respective sides. References are used only for evaluation.
- Wall time starts at container process launch and ends at process exit. It includes model loading and output writes. Queue time, scoring and verification are separate. Speedup is the sum of original times divided by the sum of optimized times on matched inputs.
- The H100 comparison used 100 cases, 236–911 tokens. The two batches had different CPU allocations (one core and two cores) and only four pairs shared a physical GPU. The A100 comparison used 84 cases, 244–849 tokens, with same-device pairing and balanced order. Nine screening cases and seven related cases were excluded before that comparison.
- The 95% bootstrap intervals resample paired inputs on H100 (10,000 draws) and groups on A100 (62 groups, 50,000 draws). They describe variation across these inputs. Training overlap and more distant homology remain possible.

## Matched 80 GB results

| Metric | H100 | A100 |
|---|---:|---:|
| Cases | 100 | 84 |
| Total wall time, original → v8 | 12,525.73 → 4,867.31 s | 17,288.62 → 7,490.35 s |
| Speedup and 95% interval | 2.573× [2.531, 2.611] | 2.308× [2.268, 2.338] |
| Trunk passes across all seeds | 10,000 → 4,225 | 8,400 → 3,553 |
| Mean time per trunk pass¹ | 1,066.7 → 817.0 ms | 1,791.7 → 1,615.5 ms |
| Highest sampled GPU memory² | 37,608 → 28,970 MiB | 33,903 → 28,477 MiB |
| Mean top-1 DockQ | 0.48801 → 0.48030 | 0.49171 → 0.49281 |
| Median top-1 DockQ | 0.62340 → 0.65029 | 0.61475 → 0.64027 |
| Mean absolute paired DockQ change | 0.03595 | 0.03779 |
| Drops / gains over 0.05 | 6 / 6 | 5 / 8 |

¹ Divide each case's trunk time by its actual pass count, then average over cases. This includes graph capture and setup.

² Whole-device samples at 500 ms for the original H100 run and 200 ms for other runs. Short-lived peaks may be missed.

For the 84 inputs common to the two panels, H100 took 9,288.57 → 3,623.17 s (2.564×). Mean top-1 DockQ changed from 0.48324 to 0.48981, with four drops over 0.05. The original scores themselves vary across GPU types.

### Sequence length

| GPU | Tokens | Cases | Speedup | Mean top-1 DockQ, original → v8 | Drops > 0.05 |
|---|---|---:|---:|---:|---:|
| H100 | ≤384 | 29 | 2.315× | 0.51958 → 0.52917 | 1 |
| H100 | 385–699 | 58 | 2.588× | 0.50712 → 0.50233 | 4 |
| H100 | ≥700 | 13 | 2.660× | 0.33231 → 0.27298 | 1 |
| A100 | ≤384 | 26 | 2.106× | 0.50572 → 0.50833 | 2 |
| A100 | 385–699 | 53 | 2.338× | 0.52881 → 0.52923 | 3 |
| A100 | ≥700 | 5 | 2.378× | 0.02558 → 0.02601 | 0 |

The long H100 group is sensitive to one large regression, 9WC7. All five long A100 cases started with low scores. The long-input results provide limited evidence about preservation of high-scoring predictions.

### All top-1 DockQ drops larger than 0.05

| GPU | PDB and signed change |
|---|---|
| H100 80 GB | 9WC7 −0.70712, 12UB −0.51332, 9Y0E −0.16676, 9N5I −0.09156, 9Q24 −0.07502, 9NPG −0.06145 |
| A100 80 GB | 9XTH −0.55453, 9RH2 −0.15069, 9Y0E −0.13780, 9Q69 −0.07001, 9NPG −0.06227 |

The 84-case A100 ablation that restored outgoing projections to floating point took 2.08% longer. Of the 62 groups, 31 improved and 31 declined. Mean absolute deviation decreased, while mean top-1 DockQ fell to 0.48243. The shipped profile keeps those projections quantized and has no target-specific exceptions.

## Where the time went

| Contribution to total time saved | H100 | A100 |
|---|---:|---:|
| Fewer trunk passes | 71.56% | 85.40% |
| Faster individual passes | 23.12% | 10.70% |
| Diffusion | 2.97% | 3.90% |
| Confidence | 0.27% | ~0% |
| Process and other overhead | 2.08% | 0.01% |

For each input with total trunk passes `P` and average time per pass `t`, attribute `(P₀ − P₁)(t₀ + t₁)/2` to fewer passes and `(t₀ − t₁)(P₀ + P₁)/2` to faster passes. Sum seconds before computing percentages. Diffusion and confidence use measured time differences. The remaining wall time is the residual. Rounding can affect totals. This accounting cannot isolate every CUDA change.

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

The failure was a hardware compatibility check. No out-of-memory error occurred and no candidates were produced. This result applies to v8. The [v9 image](sif/README.md#validation) selects the original SM80 binary on the same card. Its estimates compare against the original SIF, independently of the optimized-engine benchmarks above.
