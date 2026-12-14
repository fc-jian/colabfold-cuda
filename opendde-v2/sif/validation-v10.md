# Version 10.0 GPU validation

[Image and cycle controls](README.md) · [Reference manifest](reference-v10/manifest.json) · [22 pairs](reference-v10/paired.csv) · [68 measured runs](validation-v10.csv) · [Historical v8 study](../BENCHMARKS.md)

The paired CSV places each original cf-cuda control alongside the 10.0 default on the same physical GPU. The 22 pairs comprise ten OpenDDE v2, six Mol-1 and six Protenix v2 comparisons. The 68-run table includes those 44 runs plus 24 intermediate configurations. Slash-separated pass counts follow seed order 101–105. For group speedups divide total original seconds by total default seconds. DockQ changes are default minus original, with one top-ranked score per input.

The [paired stopping study](../benchmarks/early-stopping/) compares thresholds of 0.35, 0.20 and 0.10 Å with fixed 20 passes, all at 144 steps. It includes four additional inputs on RTX 4090. The standard 10.0 threshold remains 0.35 Å.

## OpenDDE v2 on RTX 3090 24 GB

Across four inputs the default took **515.28 s** versus **1060.54 s** for original cf-cuda, a **2.058×** ratio of total process times. Mean top-ranked DockQ changed from **0.64064** to **0.43651**. 2 of four inputs lost more than 0.05. These selected cases include previous compatibility tests and inputs with different stopping behavior. They are too few to estimate population accuracy.

| PDB | Tokens | cf-cuda (s) | v10 (s) | × | Cycles 101–105 | DockQ cf-cuda | DockQ v10 | ΔDockQ | Peak MiB v10 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 9HO4 | 236 | 132.52 | 63.76 | 2.078 | 8/8/8/8/8 | 0.93821 | 0.93443 | -0.00378 | 10,463 |
| 9LQI | 288 | 188.65 | 108.47 | 1.739 | 11/10/14/8/10 | 0.00818 | 0.00885 | +0.00067 | 12,301 |
| 10ND | 327 | 251.29 | 119.94 | 2.095 | 8/8/8/8/8 | 0.76994 | 0.41234 | -0.35760 | 13,769 |
| 9XTH | 466 | 488.08 | 223.10 | 2.188 | 9/8/8/8/8 | 0.84623 | 0.39042 | -0.45581 | 17,755 |

### Separating kernel, diffusion and stopping effects

| PDB | cf-cuda 20/200 | Portable 20/200 | Portable 20/144 | Portable 8–20/144 | 20/200 SHA matches |
|---|---:|---:|---:|---:|---:|
| 9HO4 | 132.52 s / 0.93821 | 138.09 s / 0.93815 | 128.89 s / 0.93806 | 63.76 s / 0.93443 | 0/80 |
| 9LQI | 188.65 s / 0.00818 | 187.68 s / 0.00818 | 182.91 s / 0.00818 | 108.47 s / 0.00885 | 80/80 |
| 10ND | 251.29 s / 0.76994 | 260.29 s / 0.76994 | 247.85 s / 0.77006 | 119.94 s / 0.41234 | 80/80 |
| 9XTH | 488.08 s / 0.84623 | 480.61 s / 0.30633 | 481.21 s / 0.30631 | 223.10 s / 0.39042 | 32/80 |

Each cell shows seconds / top-ranked DockQ. Only 9LQI and 10ND ran all four variants on the same card, in opposite orders. For these two inputs the successive time ratios for implementation, fewer diffusion updates and early stopping were **0.982 × 1.040 × 1.886 ≈ 1.926×**. For 9HO4 and 9XTH, the two fixed portable runs shared a second card of the same model and capacity. We exclude them from that factorization. All original-to-default comparisons use the same physical card within each input.

* **10ND.** Holding the 144-step grid fixed, early stopping changed DockQ from 0.77006 to 0.41234. All five seeds passed the two-change test at pass 8. The selected seed/sample changed from 105/4 to 101/1. A follow-up using only `--min-cycle=12` took 154.03 s and scored 0.40323 at 12/12/12/12/12 passes. This post hoc check uses a separate 3090. We kept the defaults and excluded this test from the averages.
* **9XTH.** A previous [original-image measurement](validation.csv) on another 3090 returned 0.30633 with seed/sample 103/0. The new original control returned 0.84623 with 102/4. Image, inputs, seed files, weights and MSA depth match. Only seeds 103 and 104 matched all 16 files each across original runs. This input shows substantial reference variability. The fixed 20/200 portable run matches all 80 files of that earlier original run and 32/80 from the current one. The full observed loss cannot be assigned to early stopping alone.

## OpenDDE v2 on RTX 4090 24 GB

Each input ran on one physical card across all four configurations. The image, seed inputs, MSA setting, weights and scoring procedure match the 3090 tests. Both cards use the SM80 portable binary. Drivers were 580.196.11 on RTX 4090 and 560.35.05 on RTX 3090. We compare each candidate with the original on its own device.

Across four inputs, **527.71 → 264.72 s** for a **1.993×** speedup. Mean top-ranked DockQ changed from **0.64825** to **0.44477**. Cases losing more than 0.05 were 10ND, 9XTH.

| PDB | Tokens | cf-cuda 20/200 | Portable 20/200 | Portable 20/144 | Portable 8–20/144 | Cycles 101–105 | × | ΔDockQ | Peak MiB |\n|---|---:|---:|---:|---:|---:|---|---:|---:|---:|\n| 9HO4 | 236 | 68.83 s / 0.92260 | 68.21 s / 0.92260 | 66.11 s / 0.92263 | 34.36 s / 0.94165 | 8/8/8/8/8 | 2.003 | +0.01904 | 10,303 |\n| 9LQI | 288 | 96.67 s / 0.01469 | 96.45 s / 0.01469 | 93.46 s / 0.01469 | 55.12 s / 0.00862 | 10/10/12/8/11 | 1.754 | -0.00607 | 12,109 |\n| 10ND | 327 | 123.69 s / 0.78107 | 123.23 s / 0.78107 | 119.53 s / 0.78108 | 63.54 s / 0.43990 | 8/8/8/8/13 | 1.947 | -0.34117 | 13,417 |\n| 9XTH | 466 | 238.52 s / 0.87463 | 238.17 s / 0.87463 | 231.64 s / 0.87460 | 111.71 s / 0.38890 | 9/8/8/8/8 | 2.135 | -0.48573 | 17,403 |\n
The implementation, shorter diffusion and early stopping ratios were **1.003 × 1.030 × 1.929 ≈ 1.993×**. The fixed 20/200 comparison matched 320/320 files. The 10ND follow-up on another RTX 4090 with `--min-cycle=12` used 12/13/12/13/13 passes, took 82.05 s and scored 0.81812. It is excluded from the aggregates.

**Effect of stopping at the same 144 steps.** 10ND 0.78108 → 0.43990 (-0.34118) · 9XTH 0.87460 → 0.38890 (-0.48570). The logged stopping tests passed in all five seeds of each case. A stable pair-distance estimate did not guarantee stable top-ranked DockQ. Fixed 20 passes and 144 steps took 510.74 s across four inputs (1.033× relative to original), with mean DockQ 0.64825. This small sample cannot establish a universal stopping rule.

![Process time and top-ranked DockQ against original cf-cuda on each RTX GPU](rtx-v10.png)

## Native-precision transfer

| GPU | Model | n | cf-cuda (s) | Same counts (s) | × | Default (s) | × | DockQ cf-cuda | DockQ default |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 24 GB | Mol-1 | 1 | 108.52 | 107.33 | 1.011 | 103.83 | 1.045 | 0.95806 | 0.95811 |
| RTX 4090 24 GB | Mol-1 | 1 | 58.63 | 56.74 | 1.033 | 54.77 | 1.070 | 0.95809 | 0.95226 |
| A100 80 GB | Mol-1 | 2 | 189.68 | 183.50 | 1.034 | 180.93 | 1.048 | 0.91780 | 0.91492 |
| H100 80 GB | Mol-1 | 2 | 93.47 | 89.17 | 1.048 | 89.91 | 1.040 | 0.90050 | 0.89764 |
| RTX 3090 24 GB | Protenix v2 | 1 | 37.61 | 36.53 | 1.030 | 36.53 | 1.030 | 0.96153 | 0.96153 |
| RTX 4090 24 GB | Protenix v2 | 1 | 23.33 | 21.45 | 1.087 | 21.45 | 1.087 | 0.96144 | 0.96144 |
| A100 80 GB | Protenix v2 | 2 | 70.29 | 64.95 | 1.082 | 64.95 | 1.082 | 0.59020 | 0.59020 |
| H100 80 GB | Protenix v2 | 2 | 38.55 | 37.88 | 1.018 | 37.88 | 1.018 | 0.54616 | 0.54616 |
| A100 80 GB | OpenDDE v2 | 1 | 50.63 | 45.55 | 1.112 | 23.48 | 2.157 | 0.93827 | 0.93579 |
| H100 80 GB | OpenDDE v2 | 1 | 28.27 | 23.19 | 1.219 | 12.74 | 2.220 | 0.93837 | 0.93479 |

The Mol-1 control uses 20 passes and 200 steps. The Protenix v2 control uses 10 and 200. All twelve matched-budget pairs for these two models matched 960/960 files and selected the same candidates, with identical DockQ. Actual logs show both attention directions for Mol-1 (320 and 448 channels) and Protenix v2 (256). Mol-1 also hit the gate and normalization specializations. Guards retain the native path for ineligible tensors. Reordering floating-point operations can change rounding. The observed matches are limited to these cases.

Mol-1 defaults shorten diffusion to 144 steps. On H100, 9HO4 took slightly longer than the original with a loss of 0.00573. No Mol-1 or Protenix v2 default lost more than 0.05. The optimized OpenDDE v2 rows on H100 and A100 include reduced-precision projections and are separate regression checks. A one-input group contains 9HO4, two inputs also include 9XTH.

## Protocol

* Linux x86-64, CUDA 12.6, original cf-cuda and the [version 10 image](README.md#validation). Per input, keep weights, inline features, CCD, MSA setting, seeds 101–105 and five samples per seed fixed. Use the maximum unrounded ranking CSV score to choose one structure before DockQ 2.1.3. Compare 25 structures, 25 summaries, 25 confidence matrices and five ranking files by SHA-256.
* The timer covers process launch through exit, including engine load and writes. Image and input checks, device queries, input generation and scoring are outside this interval. The GPU memory figure is whole-device usage sampled every 200 ms and can miss short peaks. Each combination ran once. Startup and device variability can dominate small speed differences.
* The CSV labels `stock`, `fixed`, `tail` and `default` denote the original control, the implementation with matched counts, the 20-pass compressed schedule, and model defaults. For Protenix v2 the default already matches the control counts. The kernel field lists width / operation / direction. Codes 1, 2, 4 and 16 mean attention, center normalization, gate and input normalization. Direction 1 denotes transposed input.
* Separate runtime checks on H100 covered one fixed pass and a 3–5 pass interval for all three tested models. Other model families and other devices were checked at the interface level only.
