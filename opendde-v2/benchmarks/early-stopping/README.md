# Testing stricter adaptive stopping on RTX

[Image and defaults](../../sif/README.md) · [Summary](summary.csv) · [Measurements](measurements.csv) · [Study source](prepare.py)

These experiments vary only the RMS threshold in the native-precision OpenDDE v2 path. The version 10 default remains **0.35 Å**. The RMS changes in global and inter-chain distances must both fall below the threshold twice in succession. The adaptive interval is 8–20 trunk passes, counting the first. Each tested stopping policy uses the same 144 nonuniform diffusion steps, with seeds 101–105 and five samples per seed.

On RTX 4090, **0.20 Å** recovered much of the lost DockQ on 10ND (0.43990 → 0.84481) and 9XTH (0.38890 → 0.85201). It cut the observed four-case speedup from 1.991× to 1.221×. In the additional four inputs the mean changed by -0.00021 and speedup fell from 1.944× to 1.594×. A lower threshold is useful on some difficult cases and can add substantial work on others.

On RTX 3090, 0.20 Å took 10ND from 0.41234 to 0.77154. For 9XTH, the paired 20/144 reference returned 0.30631, while 0.20 Å returned 0.08076. [Two earlier original-engine measurements](../../sif/validation-v10.md) varied from 0.30633 to 0.84623. The 0.35 Å run in this study also scored 0.08076, compared with 0.39042 in the prior 10.0 run on another 3090. At 0.20 Å the five seeds ran 20/20/12/20/20 passes. Only seed 103 stopped early. Its 16 output files were the only ones to differ from the paired 20/144 control, and the selected seed/sample changed from 103/0 to 103/2. At 0.10 Å all 80 files matched 20/144. This separates the loss caused by stopping in this run from the variability across earlier original controls.

![The two cases that motivated tighter stopping criteria](stopping.png)

## Reading the tables

For each pair of adjacent thresholds, we checked that the RMS values logged before the earlier stop matched. When the same seed ran the same number of passes, all 16 output files matched.

Each row aggregates four inputs. Cycles gives the mean across the 20 seeds, and At cap counts seeds completing 20 passes. Ratios divide total reference seconds by total policy seconds. Original cf-cuda used 20 passes and 200 diffusion steps. For the effect of stopping alone, compare against the same-card 20/144 run. Loss counts and changes use top-ranked DockQ relative to 20/144. Process time includes container launch, model loading, inference and writes. Input preparation, checks and DockQ evaluation are separate.

| GPU | RMS Å | Cycles | At cap | Seconds | × cf-cuda | × 20/144 | DockQ | Δ vs 20/144 | Loss > 0.05 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3090 | cf-cuda | 20.00 | 20/20 | 1060.54 | 1.000 | 0.976 | 0.64064 | +0.13499 | 0/4 |
| 3090 | fixed20 | 20.00 | 20/20 | 1035.03 | 1.025 | 1.000 | 0.50565 | +0.00000 | 0/4 |
| 3090 | 0.35 | 8.90 | 0/20 | 535.87 | 1.979 | 1.932 | 0.35910 | -0.14655 | 2/4 |
| 3090 | 0.20 | 14.50 | 9/20 | 846.48 | 1.253 | 1.223 | 0.44873 | -0.05692 | 1/4 |
| 3090 | 0.10 | 15.65 | 10/20 | 916.57 | 1.157 | 1.129 | 0.50505 | -0.00060 | 0/4 |
| 4090 | cf-cuda | 20.00 | 20/20 | 527.71 | 1.000 | 0.972 | 0.64825 | -0.00000 | 0/4 |
| 4090 | fixed20 | 20.00 | 20/20 | 512.91 | 1.029 | 1.000 | 0.64825 | +0.00000 | 0/4 |
| 4090 | 0.35 | 8.85 | 0/20 | 265.00 | 1.991 | 1.935 | 0.44477 | -0.20348 | 2/4 |
| 4090 | 0.20 | 14.80 | 7/20 | 432.17 | 1.221 | 1.187 | 0.66329 | +0.01504 | 0/4 |
| 4090 | 0.10 | 15.65 | 9/20 | 451.04 | 1.170 | 1.137 | 0.65886 | +0.01061 | 0/4 |
| 4090 extra | cf-cuda | 20.00 | 20/20 | 426.90 | 1.000 | 0.967 | 0.64079 | +0.00139 | 0/4 |
| 4090 extra | fixed20 | 20.00 | 20/20 | 412.84 | 1.034 | 1.000 | 0.63940 | +0.00000 | 0/4 |
| 4090 extra | 0.35 | 8.80 | 0/20 | 219.54 | 1.944 | 1.880 | 0.64349 | +0.00409 | 0/4 |
| 4090 extra | 0.20 | 11.05 | 5/20 | 267.87 | 1.594 | 1.541 | 0.64328 | +0.00388 | 0/4 |
| 4090 extra | 0.10 | 11.20 | 5/20 | 269.90 | 1.582 | 1.530 | 0.64328 | +0.00388 | 0/4 |

## Individual results

Each cell reports mean passes / top-ranked DockQ. The first four cases were observed on both GPUs. Their original controls come from the [preceding study](../../sif/validation-v10.csv) on the same GPU model and capacity. The strictness experiment ran all four 144-step variants on a single physical card per input, with order varied across inputs.

| GPU | Case | Tokens | 0.35 | 0.20 | 0.10 | 20 / 144 | cf-cuda 20 / 200 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 | 9HO4 | 236 | 8.0 / 0.93443 | 8.0 / 0.93443 | 8.0 / 0.93443 | 20.0 / 0.93806 | 20.0 / 0.93821 |
| 3090 | 9LQI | 288 | 10.6 / 0.00885 | 20.0 / 0.00818 | 20.0 / 0.00818 | 20.0 / 0.00818 | 20.0 / 0.00818 |
| 3090 | 10ND | 327 | 8.0 / 0.41234 | 11.6 / 0.77154 | 14.6 / 0.77130 | 20.0 / 0.77006 | 20.0 / 0.76994 |
| 3090 | 9XTH | 466 | 9.0 / 0.08076 | 18.4 / 0.08076 | 20.0 / 0.30631 | 20.0 / 0.30631 | 20.0 / 0.84623 |
| 4090 | 9HO4 | 236 | 8.0 / 0.94165 | 8.0 / 0.94165 | 8.0 / 0.94165 | 20.0 / 0.92263 | 20.0 / 0.92260 |
| 4090 | 9LQI | 288 | 10.2 / 0.00862 | 19.0 / 0.01469 | 20.0 / 0.01469 | 20.0 / 0.01469 | 20.0 / 0.01469 |
| 4090 | 10ND | 327 | 9.0 / 0.43990 | 13.4 / 0.84481 | 15.0 / 0.81692 | 20.0 / 0.78108 | 20.0 / 0.78107 |
| 4090 | 9XTH | 466 | 8.2 / 0.38890 | 18.8 / 0.85201 | 19.6 / 0.86220 | 20.0 / 0.87460 | 20.0 / 0.87463 |
| 4090 extra | 9HO6 | 241 | 8.0 / 0.95354 | 8.0 / 0.95354 | 8.0 / 0.95354 | 20.0 / 0.94784 | 20.0 / 0.95369 |
| 4090 extra | 46GH | 281 | 8.0 / 0.79735 | 8.0 / 0.79735 | 8.0 / 0.79735 | 20.0 / 0.78771 | 20.0 / 0.78752 |
| 4090 extra | 9ZRN | 333 | 11.2 / 0.06586 | 20.0 / 0.06501 | 20.0 / 0.06501 | 20.0 / 0.06501 | 20.0 / 0.06501 |
| 4090 extra | 9O7I | 352 | 8.0 / 0.75721 | 8.2 / 0.75721 | 8.8 / 0.75721 | 20.0 / 0.75704 | 20.0 / 0.75693 |

### Losses exceeding 0.05 versus fixed 20/144

| GPU | 0.35 | 0.20 | 0.10 |
|---|---|---|---|
| 3090 | 10ND (-0.35771), 9XTH (-0.22555) | 9XTH (-0.22555) | — |
| 4090 | 10ND (-0.34118), 9XTH (-0.48570) | — | — |
| 4090 extra | — | — | — |

Against the paired 20/144 control, the number of losses above 0.05 was 4/12 at 0.35 Å, 1/12 at 0.20 Å and 0/12 at 0.10 Å. Against original cf-cuda 20/200 the counts were 4/12, 1/12 and 1/12. The remaining loss at 0.10 Å was 9XTH on the 3090. These 12 GPU and input combinations cover only eight distinct inputs.

## What happened after a stopping point

In a post hoc check, the RTX 3090 trace for 9XTH seed 103 showed maximum RMS changes of 0.15857 and 0.13519 Å at passes 11 and 12. Both 0.35 and 0.20 Å stopped there. In the paired 0.10 Å trace, the value was still 0.19680 Å at pass 13 but rose to 0.41175 Å at pass 14. A requirement of three consecutive changes below 0.20 Å would also have triggered before this rebound. We did not measure the DockQ of a pass-13 prediction.

For the 60 early stops at 0.35 Å, the 0.10 Å trace contained two further RMS observations in 35 instances. Eleven exceeded or equaled the original threshold on the next pass and 21 within two passes. At 0.20 Å, 9 out of 39 early stops had two further observations, with 4 reaching the threshold on the next pass and 5 within two passes. See `later_two_observed`, `rebound_next` and `rebound_within_two` in the measurements. Cases with available follow-up favor slower convergence. These counts cannot estimate the overall probability of a rebound or loss in DockQ.

## How the cases were selected

The four initial cases informed the thresholds. We added one RTX 4090 input in each of four token intervals, 200–249, 250–299, 300–349 and 350–399. After excluding the initial four inputs, we picked the smallest SHA-256 of the UTF-8 string `cf27-rms-holdout-v1:` followed by the input identifier in each interval. To reproduce this choice, use the H100 rows of the [historical case list](../cases.csv). The identifier format is `abag_pdb_0000<pdb>_<index>_fv`, with the four-character PDB ID in lowercase. Among eligible rows the index is 1 for 9JKR, 9LFL, 9MY8 and 9NSD, 2 for 9LF8 and 9Q69, and 0 for the others.

Those four additional inputs ran all five configurations, including original cf-cuda, on the same card per input. They were sampled from the existing benchmark, without filtering by measured quality or sequence homology. This small study cannot establish a universal cutoff.

## Reproduce the experimental image

Use the [image build prerequisites](../../sif/README.md#build-the-image) and a fresh recursive checkout. The helper copies the source into a new `rms-study` directory. The following commands build a separate experimental SIF. The source checkout and the standard image retain their normal behavior.

```bash
export CUDA_HOME=/usr/local/cuda-12.6
python3 opendde-v2/benchmarks/early-stopping/prepare.py
python3 opendde-v2/build.py --arch both --verify --build-dir rms-study/build
python3 opendde-v2/portable/build.py --arch sm90a --build-dir rms-study/build
python3 rms-study/portable/build.py --arch sm80 --build-dir rms-study/build
python3 rms-study/sif/build_sif.py --original "$ORIGINAL_SIF" --engines rms-study/build --output rms-release
(cd rms-release && sha256sum -c FILES.sha256)
```

Expose one RTX 3090 or 4090. Supply the input, unexpanded token count, weights and CCD as in the [runner guide](../../sif/README.md#using-an-existing-release). Use fresh work directories. Only this experimental runner passes `CF27_STOP_RMS` through the container's clean environment.

```bash
for rms in 0.35 0.20 0.10; do
  CF27_STOP_RMS="$rms" python3 rms-release/run5x5.py "$INPUT_JSON" "$WORK-$rms" \
    --model opendde_v2 --tokens "$TOKENS" --weights "$WEIGHTS" --ccd "$CCD" --max-msa 1280
done
python3 rms-release/run5x5.py "$INPUT_JSON" "$WORK-fixed" \
  --model opendde_v2 --tokens "$TOKENS" --weights "$WEIGHTS" --ccd "$CCD" \
  --max-msa 1280 --min-cycle 20 --max-cycle 20
```

Check `CF27_STUDY threshold=... streak=2` and the per-seed events in `inference.log`. The threshold is inactive with equal cycle bounds. Only the OpenDDE v2 portable SM80 route was tested. The standard 10.0 launcher does not implement this experimental switch.
